"""Browser QA with a deliberately model-free server; never used by production."""

from __future__ import annotations

import io
import os
import socket
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path

import uvicorn
from playwright.sync_api import Route, expect, sync_playwright

from app.main import create_app
from app.infer import PreparedAudio, SpeakerCounter
from app.settings import WebSettings
from app.test_web import StubCounter, WorkerHarness, wav_bytes


class BrowserCounter(StubCounter):
    """Use real media decoding with a fixed, explicitly test-only speaker result."""

    def __init__(self) -> None:
        super().__init__()
        self.decoder = SpeakerCounter(device="cpu")

    def prepare(self, path: str | Path, decode_dir: Path | None = None) -> PreparedAudio:
        """Decode real browser media before returning the test-only speaker count."""
        return self.decoder.prepare(path, decode_dir)


class BrowserChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.counter = BrowserCounter()
        cls.directory = tempfile.TemporaryDirectory()
        settings = WebSettings(state_dir=Path(cls.directory.name))
        cls.harness = WorkerHarness(cls.counter, settings).start()
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        cls.url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        cls.server = uvicorn.Server(uvicorn.Config(
            create_app(settings), log_level="warning", lifespan="on"
        ))
        cls.server_thread = threading.Thread(
            target=cls.server.run, kwargs={"sockets": [sock]}, daemon=True
        )
        cls.server_thread.start()
        for _ in range(100):
            if cls.server.started:
                break
            time.sleep(.05)
        if not cls.server.started:
            raise RuntimeError("QA server did not start")
        cls.playwright = sync_playwright().start()
        cls.browser = cls.playwright.chromium.launch(
            headless=True,
            args=["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"],
        )
        cls.artifacts = Path(os.environ.get("SPK_QA_ARTIFACTS", "/private/tmp/speaker-counter-qa"))
        cls.artifacts.mkdir(parents=True, exist_ok=True)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.browser.close()
        cls.playwright.stop()
        cls.server.should_exit = True
        cls.server_thread.join(timeout=5)
        cls.harness.close()
        cls.directory.cleanup()

    def setUp(self) -> None:
        self.context = self.browser.new_context(
            viewport={"width": 1440, "height": 1100}, permissions=["microphone"]
        )
        self.page = self.context.new_page()
        self.errors: list[str] = []
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))

    def tearDown(self) -> None:
        self.context.close()
        self.assertEqual(self.errors, [], "Uncaught browser JavaScript errors")

    def open(self) -> None:
        self.page.goto(self.url)
        expect(self.page.locator("#connectionText")).to_have_text("Service ready")

    def upload(self, name: str = "conversation.wav") -> None:
        self.page.locator("#fileInput").set_input_files(
            {"name": name, "mimeType": "audio/wav", "buffer": wav_bytes()}
        )
        expect(self.page.locator("#preview")).to_be_visible()

    def hold_upload(self) -> None:
        """Control upload events without transferring hundreds of megabytes in QA."""
        self.page.add_init_script("""
          window.uploadSubmissions = 0;
          window.XMLHttpRequest = class extends EventTarget {
            constructor() {
              super();
              this.upload = new EventTarget();
              this.aborted = false;
              window.heldUpload = this;
            }
            open() {}
            send() { window.uploadSubmissions += 1; }
            abort() {
              this.aborted = true;
              this.dispatchEvent(new Event('abort'));
            }
          };
        """)

    def pause_clock(self) -> None:
        """Advance timeout tests explicitly instead of waiting several minutes."""
        self.page.clock.install(time=0)
        self.page.clock.pause_at(1000)

    def expose_microphone(self) -> None:
        """Expose real test-device tracks so OS interruptions can be simulated."""
        self.page.add_init_script("""
          const originalGetUserMedia = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
          navigator.mediaDevices.getUserMedia = async (options) => {
            const stream = await originalGetUserMedia(options);
            window.testMicrophoneStream = stream;
            if (window.testMicrophoneState === 'missing') {
              stream.getTracks().forEach(track => track.stop());
              return new MediaStream();
            }
            if (window.testMicrophoneState === 'ended') {
              stream.getTracks().forEach(track => track.stop());
            }
            if (window.testMicrophoneState === 'muted') {
              stream.getAudioTracks().forEach(track => Object.defineProperty(track, 'muted', {
                configurable: true, get: () => window.testMicrophoneState === 'muted',
              }));
            }
            return stream;
          };
        """)

    def fixture_recorder(self) -> None:
        """Control recorder output while retaining real microphone ownership/cleanup."""
        self.expose_microphone()
        self.page.add_init_script("""
          const NativeRecorder = window.MediaRecorder;
          window.MediaRecorder = class {
            static isTypeSupported(type) { return NativeRecorder.isTypeSupported(type); }
            constructor(stream, options = {}) {
              this.mimeType = window.testRecordingType || options.mimeType || 'audio/webm';
              this.state = 'inactive';
            }
            start() { this.state = 'recording'; }
            stop() {
              if (this.state === 'inactive') return;
              this.state = 'inactive';
              window.finishTestRecording = () => {
                const data = new Blob([new Uint8Array(window.testRecordingBytes || [])], { type: this.mimeType });
                if (this.ondataavailable) this.ondataavailable({ data });
                if (this.onstop) this.onstop();
              };
              if (!window.holdTestRecordingStop) queueMicrotask(window.finishTestRecording);
            }
          };
        """)

    def test_responsive_layouts_have_no_overflow_or_panel_overlaps(self) -> None:
        self.open()
        self.page.screenshot(path=str(self.artifacts / "desktop.png"), full_page=True)
        for width in (320, 375, 390, 680, 768, 1024, 1440):
            with self.subTest(width=width):
                self.page.set_viewport_size({"width": width, "height": 1000})
                result = self.page.evaluate("""() => {
                  const input = document.querySelector('.input-panel').getBoundingClientRect();
                  const output = document.querySelector('.result-panel').getBoundingClientRect();
                  const drop = document.querySelector('#dropZone').getBoundingClientRect();
                  const button = document.querySelector('#analyse').getBoundingClientRect();
                  return {
                    overflow: document.documentElement.scrollWidth > innerWidth,
                    overlap: input.left < output.right && input.right > output.left
                      && input.top < output.bottom && input.bottom > output.top,
                    controlsOverlap: drop.bottom > button.top
                  };
                }""")
                self.assertFalse(result["overflow"], f"Horizontal overflow at {width}px")
                self.assertFalse(result["overlap"], f"Overlapping panels at {width}px")
                self.assertFalse(result["controlsOverlap"], f"Overlapping controls at {width}px")

    def test_upload_preview_analysis_and_long_filename_on_mobile(self) -> None:
        self.open()
        self.page.set_viewport_size({"width": 375, "height": 900})
        self.upload("a-very-long-conversation-name-" * 7 + ".wav")
        expect(self.page.locator("#analyse")).to_be_enabled()
        self.assertFalse(self.page.evaluate("document.documentElement.scrollWidth > innerWidth"))
        self.page.locator("#analyse").click()
        expect(self.page.locator("#speakerCount")).to_have_text("2")
        expect(self.page.locator("#resultBadge")).to_have_text("Analysis complete")
        expect(self.page.locator("#metrics")).to_be_visible()
        self.page.screenshot(path=str(self.artifacts / "mobile-result.png"), full_page=True)
        self.page.locator("#startAgain").click()
        expect(self.page.locator("#preview")).to_be_hidden()
        expect(self.page.locator("#analyse")).to_be_disabled()

    def test_actual_mediarecorder_capture_can_be_previewed_and_submitted(self) -> None:
        self.open()
        self.page.locator("#recordTab").click()
        self.page.locator("#recordButton").click()
        try:
            expect(self.page.locator("#recordingLabel")).to_have_text(
                "RECORDING IN PROGRESS", timeout=15000
            )
        except AssertionError as exc:
            self.fail(f"Microphone did not start: {self.page.locator('#noticeText').inner_text()}; {exc}")
        expect(self.page.locator("#uploadTab")).to_be_disabled()
        self.page.wait_for_timeout(1800)
        self.page.screenshot(path=str(self.artifacts / "microphone.png"), full_page=True)
        self.page.locator("#recordButton").click()
        expect(self.page.locator("#preview")).to_be_visible()
        expect(self.page.locator("#fileName")).to_contain_text("recording-")
        expect(self.page.locator("#analyse")).to_be_enabled()
        self.assertFalse(self.page.evaluate("document.documentElement.scrollWidth > innerWidth"))
        self.page.locator("#analyse").click()
        expect(self.page.locator("#speakerCount")).to_have_text("2")

    def test_interrupted_microphone_is_discarded_and_a_fresh_take_works(self) -> None:
        self.expose_microphone()
        uploads: list[str] = []
        self.page.on("request", lambda request: uploads.append(request.url)
                     if request.method == "POST" and request.url.endswith("/diarize") else None)
        for event in ("mute", "ended", "disabled"):
            with self.subTest(event=event):
                self.open()
                self.page.locator("#recordTab").click()
                self.page.locator("#recordButton").click()
                expect(self.page.locator("#recordingLabel")).to_have_text("RECORDING IN PROGRESS")
                self.page.evaluate("""event => {
                  const track = testMicrophoneStream.getAudioTracks()[0];
                  window.previousMicrophoneTrack = track;
                  if (event === 'mute') {
                    Object.defineProperty(track, 'muted', { configurable: true, value: true });
                    track.dispatchEvent(new Event('mute'));
                  } else if (event === 'ended') {
                    track.stop();
                    track.dispatchEvent(new Event('ended'));
                  } else {
                    track.enabled = false;
                  }
                }""", event)
                expect(self.page.locator("#noticeText")).to_contain_text("Recording was interrupted")
                expect(self.page.locator("#recordButtonText")).to_have_text("Start recording")
                expect(self.page.locator("#preview")).to_be_hidden()
                expect(self.page.locator("#analyse")).to_be_disabled()
                self.assertTrue(self.page.evaluate("testMicrophoneStream.getTracks().every(track => track.readyState === 'ended')"))
                before = len(uploads)
                self.page.evaluate("document.querySelector('#analyse').dispatchEvent(new Event('click'))")
                self.assertEqual(len(uploads), before)
                self.page.locator("#recordButton").click()
                expect(self.page.locator("#recordingLabel")).to_have_text("RECORDING IN PROGRESS")
                self.page.evaluate("previousMicrophoneTrack.dispatchEvent(new Event('mute'))")
                expect(self.page.locator("#recordingLabel")).to_have_text("RECORDING IN PROGRESS")
                self.page.wait_for_timeout(1800)
                self.page.locator("#recordButton").click()
                expect(self.page.locator("#analyse")).to_be_enabled()
                self.page.locator("#analyse").click()
                expect(self.page.locator("#speakerCount")).to_have_text("2")
                self.assertEqual(len(uploads), before + 1)

    def test_initially_muted_microphone_waits_for_unmute_before_recording(self) -> None:
        self.expose_microphone()
        self.open()
        self.page.evaluate("window.testMicrophoneState = 'muted'")
        self.page.locator("#recordTab").click()
        self.page.locator("#recordButton").click()
        expect(self.page.locator("#recordButtonText")).to_have_text("Waiting for microphone…")
        expect(self.page.locator("#recordingLabel")).not_to_have_text("RECORDING IN PROGRESS")
        self.page.evaluate("""() => {
          window.testMicrophoneState = null;
          testMicrophoneStream.getAudioTracks()[0].dispatchEvent(new Event('unmute'));
        }""")
        expect(self.page.locator("#recordingLabel")).to_have_text("RECORDING IN PROGRESS")
        self.page.wait_for_timeout(1800)
        self.page.locator("#recordButton").click()
        expect(self.page.locator("#analyse")).to_be_enabled()

    def test_unavailable_microphone_times_out_or_cancels_and_upload_still_works(self) -> None:
        self.expose_microphone()
        for scenario in ("timeout", "cancel", "missing", "ended"):
            with self.subTest(scenario=scenario):
                self.open()
                state = "muted" if scenario in ("timeout", "cancel") else scenario
                self.page.evaluate("state => { window.testMicrophoneState = state; }", state)
                self.page.locator("#recordTab").click()
                self.page.locator("#recordButton").click()
                if scenario == "cancel":
                    expect(self.page.locator("#recordButtonText")).to_have_text("Waiting for microphone…")
                    self.page.locator("#cancelRecording").click()
                    expect(self.page.locator("#notice")).to_be_hidden()
                else:
                    expect(self.page.locator("#noticeText")).to_contain_text("microphone is unavailable")
                expect(self.page.locator("#recordButtonText")).to_have_text("Start recording")
                self.assertTrue(self.page.evaluate("testMicrophoneStream.getTracks().every(track => track.readyState === 'ended')"))
                self.page.locator("#uploadTab").click()
                self.upload()
                expect(self.page.locator("#analyse")).to_be_enabled()

    def test_empty_and_unreadable_microphone_recordings_cannot_be_submitted(self) -> None:
        self.fixture_recorder()
        uploads: list[str] = []
        self.page.on("request", lambda request: uploads.append(request.url)
                     if request.method == "POST" and request.url.endswith("/diarize") else None)
        for size in (0, 1024):
            with self.subTest(size=size):
                self.open()
                self.page.evaluate("size => { window.testRecordingBytes = Array(size).fill(0); }", size)
                self.page.locator("#recordTab").click()
                self.page.locator("#recordButton").click()
                expect(self.page.locator("#recordingLabel")).to_have_text("RECORDING IN PROGRESS")
                self.page.locator("#recordButton").click()
                message = "No audio was saved" if size == 0 else "microphone recording could not be read"
                expect(self.page.locator("#noticeText")).to_contain_text(message)
                expect(self.page.locator("#analyse")).to_be_disabled()
                self.page.evaluate("document.querySelector('#analyse').dispatchEvent(new Event('click'))")
                self.assertEqual(uploads, [])
                self.assertTrue(self.page.evaluate("testMicrophoneStream.getTracks().every(track => track.readyState === 'ended')"))
                self.page.locator("#uploadTab").click()
                self.upload()
                expect(self.page.locator("#analyse")).to_be_enabled()

    def test_microphone_preview_gates_submission_and_preserves_tiny_silent_audio(self) -> None:
        self.fixture_recorder()
        self.page.add_init_script("""
          window.previewReadyState = Object.getOwnPropertyDescriptor(HTMLMediaElement.prototype, 'readyState').get;
          Object.defineProperty(HTMLMediaElement.prototype, 'readyState', {
            configurable: true,
            get() { return this.id === 'audioPreview' && window.holdPreview ? 0 : previewReadyState.call(this); },
          });
        """)
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(16000)
            audio.writeframes(b"\x00\x00" * 64)
        self.assertLess(len(buffer.getvalue()), 1024)
        self.open()
        self.page.evaluate("""bytes => {
          window.testRecordingBytes = bytes;
          window.testRecordingType = 'audio/wav';
          window.holdPreview = true;
        }""", list(buffer.getvalue()))
        uploads: list[str] = []
        self.page.on("request", lambda request: uploads.append(request.url)
                     if request.method == "POST" and request.url.endswith("/diarize") else None)
        self.page.locator("#recordTab").click()
        self.page.locator("#recordButton").click()
        expect(self.page.locator("#recordingLabel")).to_have_text("RECORDING IN PROGRESS")
        self.page.locator("#recordButton").click()
        expect(self.page.locator("#analyseText")).to_have_text("Checking recording…")
        expect(self.page.locator("#analyse")).to_be_disabled()
        self.page.evaluate("document.querySelector('#analyse').dispatchEvent(new Event('click'))")
        self.assertEqual(uploads, [])
        self.page.wait_for_function("previewReadyState.call(document.querySelector('#audioPreview')) >= 2")
        self.page.evaluate("""() => {
          window.holdPreview = false;
          document.querySelector('#audioPreview').dispatchEvent(new Event('canplay'));
        }""")
        expect(self.page.locator("#analyse")).to_be_enabled()
        self.page.locator("#analyse").click()
        expect(self.page.locator("#speakerCount")).to_have_text("2")
        self.assertEqual(len(uploads), 1)
        self.page.evaluate("""() => {
          const audio = document.querySelector('#audioPreview');
          Object.defineProperty(audio, 'error', { configurable: true, value: { code: 3 } });
          audio.dispatchEvent(new Event('error'));
        }""")
        expect(self.page.locator("#analyse")).to_be_disabled()
        expect(self.page.locator("#noticeText")).to_contain_text("microphone recording could not be read")

    def test_unpreviewable_uploaded_file_still_reaches_server_validation(self) -> None:
        self.open()
        self.page.locator("#fileInput").set_input_files(
            {"name": "unreadable.m4a", "mimeType": "audio/mp4", "buffer": b"not-a-valid-audio-file"}
        )
        expect(self.page.locator("#previewHint")).to_contain_text("server can still try")
        expect(self.page.locator("#analyse")).to_be_enabled()
        with self.page.expect_request("**/diarize"):
            self.page.locator("#analyse").click()
        expect(self.page.locator("#noticeText")).to_contain_text("no decodable audio stream")

    def test_late_recorder_stop_after_pagehide_cannot_restore_a_clip(self) -> None:
        self.fixture_recorder()
        self.open()
        self.page.evaluate("""() => {
          window.holdTestRecordingStop = true;
          window.testRecordingBytes = Array(1024).fill(0);
        }""")
        self.page.locator("#recordTab").click()
        self.page.locator("#recordButton").click()
        expect(self.page.locator("#recordingLabel")).to_have_text("RECORDING IN PROGRESS")
        self.page.evaluate("window.dispatchEvent(new Event('pagehide'))")
        self.page.evaluate("window.finishTestRecording()")
        expect(self.page.locator("#preview")).to_be_hidden()
        expect(self.page.locator("#analyse")).to_be_disabled()
        self.assertTrue(self.page.evaluate("testMicrophoneStream.getTracks().every(track => track.readyState === 'ended')"))

    def test_microphone_denial_recovers_without_disabling_upload(self) -> None:
        self.page.add_init_script("""
          navigator.mediaDevices.getUserMedia = async () => {
            throw new DOMException('Permission denied', 'NotAllowedError');
          };
        """)
        self.open()
        self.page.locator("#recordTab").click()
        self.page.locator("#recordButton").click()
        expect(self.page.locator("#noticeText")).to_contain_text("denied")
        expect(self.page.locator("#uploadTab")).to_be_enabled()
        self.page.locator("#uploadTab").click()
        self.upload()
        expect(self.page.locator("#analyse")).to_be_enabled()

    def test_pending_microphone_permission_can_be_cancelled(self) -> None:
        self.page.add_init_script("""
          navigator.mediaDevices.getUserMedia = () => new Promise(() => {});
        """)
        self.open()
        self.page.locator("#recordTab").click()
        self.page.locator("#recordButton").click()
        expect(self.page.locator("#recordButtonText")).to_contain_text("Waiting")
        self.page.locator("#cancelRecording").click()
        expect(self.page.locator("#uploadTab")).to_be_enabled()
        expect(self.page.locator("#recordButtonText")).to_have_text("Start recording")

    def test_upload_errors_are_readable_and_controls_recover(self) -> None:
        self.open()
        self.upload()
        self.page.route("**/diarize", lambda route: route.fulfill(
            status=413, json={"detail": "Choose a smaller file."}
        ))
        self.page.locator("#analyse").click()
        expect(self.page.locator("#noticeText")).to_have_text("Choose a smaller file.")
        expect(self.page.locator("#analyse")).to_be_enabled()
        expect(self.page.locator("#uploadTab")).to_be_enabled()

    def test_status_connection_failure_can_resume_without_another_upload(self) -> None:
        self.pause_clock()
        self.open()
        self.upload()
        uploads: list[str] = []
        self.page.on("request", lambda request: uploads.append(request.url)
                     if request.method == "POST" and request.url.endswith("/diarize") else None)
        attempts: list[bool] = []

        def status(route: Route) -> None:
            attempts.append(True)
            if len(attempts) <= 4:
                route.fulfill(status=503, json={"detail": "Connection interrupted"})
            else:
                route.fulfill(json={"status": "done", "result": {
                    "num_speakers": 2, "speech_sec": 2, "duration_sec": 3,
                }})

        self.page.route("**/jobs/*", status)
        self.page.locator("#analyse").click()
        for attempt, delay in ((1, 1000), (2, 2000), (3, 4000)):
            expect(self.page.locator("#processingHint")).to_contain_text(f"({attempt} of 3)")
            self.page.clock.run_for(delay)
        expect(self.page.locator("#checkResult")).to_be_visible()
        expect(self.page.locator("#analyseText")).to_have_text("Check analysis status")
        self.page.locator("#analyse").click()
        expect(self.page.locator("#speakerCount")).to_have_text("2")
        self.assertEqual(len(uploads), 1)
        self.assertEqual(len(attempts), 5)

    def test_temporary_status_failures_retry_automatically_without_another_upload(self) -> None:
        self.pause_clock()
        self.open()
        self.upload()
        uploads: list[str] = []
        self.page.on("request", lambda request: uploads.append(request.url)
                     if request.method == "POST" and request.url.endswith("/diarize") else None)
        attempts: list[bool] = []

        def status(route: Route) -> None:
            attempts.append(True)
            if len(attempts) == 1:
                route.fulfill(status=502, content_type="text/html", body="<h1>Bad gateway</h1>")
            elif len(attempts) == 2:
                route.abort("failed")
            elif len(attempts) == 3:
                route.fulfill(status=503, json={"detail": "Temporarily unavailable"})
            else:
                route.fulfill(json={"status": "done", "result": {
                    "num_speakers": 2, "speech_sec": 2, "duration_sec": 3,
                }})

        self.page.route("**/jobs/*", status)
        self.page.locator("#analyse").click()
        for attempt, delay in ((1, 1000), (2, 2000), (3, 4000)):
            expect(self.page.locator("#processingHint")).to_contain_text(f"({attempt} of 3)")
            self.page.clock.run_for(delay)
        expect(self.page.locator("#speakerCount")).to_have_text("2")
        expect(self.page.locator("#notice")).to_be_hidden()
        expect(self.page.locator("#checkResult")).to_be_hidden()
        self.assertEqual(len(uploads), 1)
        self.assertEqual(len(attempts), 4)

    def test_status_response_body_failures_retry_without_another_upload(self) -> None:
        self.pause_clock()
        # Keep response-failure checks independent of queue scheduling and the paused clock.
        self.page.route("**/jobs/*", lambda route: route.fulfill(json={
            "status": "done", "result": {"num_speakers": 2, "speech_sec": 2, "duration_sec": 3},
        }))
        self.page.add_init_script("""
          const originalFetch = window.fetch;
          window.statusRequests = 0;
          window.fetch = (url, options) => {
            if (String(url).startsWith('/jobs/') && ++window.statusRequests === 1) {
              return Promise.resolve({
                ok: true,
                json: () => new Promise((resolve, reject) => {
                  if (window.disconnectResponseBody) {
                    reject(new TypeError('Connection lost reading response body'));
                    return;
                  }
                  options.signal.addEventListener('abort', () => {
                    reject(new DOMException('Response body timed out', 'AbortError'));
                  }, { once: true });
                }),
              });
            }
            return originalFetch(url, options);
          };
        """)
        uploads: list[str] = []
        self.page.on("request", lambda request: uploads.append(request.url)
                     if request.method == "POST" and request.url.endswith("/diarize") else None)
        for disconnect in (False, True):
            with self.subTest(disconnect=disconnect):
                uploads.clear()
                self.open()
                self.upload()
                self.page.evaluate("disconnect => { window.disconnectResponseBody = disconnect; }", disconnect)
                self.page.locator("#analyse").click()
                self.page.wait_for_function("window.statusRequests === 1")
                if not disconnect:
                    self.page.clock.run_for(20000)
                expect(self.page.locator("#processingHint")).to_contain_text("(1 of 3)")
                self.page.clock.run_for(1000)
                expect(self.page.locator("#speakerCount")).to_have_text("2")
                self.assertEqual(self.page.evaluate("window.statusRequests"), 2)
                self.assertEqual(len(uploads), 1)

    def test_upload_progress_allows_transfers_longer_than_two_minutes(self) -> None:
        self.pause_clock()
        self.hold_upload()
        self.open()
        self.upload()
        self.page.route("**/jobs/slow-upload", lambda route: route.fulfill(json={
            "status": "done", "result": {"num_speakers": 2, "speech_sec": 2, "duration_sec": 3},
        }))
        self.page.locator("#analyse").click()
        for loaded in (25, 50, 75):
            self.page.clock.run_for(60000)
            self.page.evaluate("""loaded => heldUpload.upload.dispatchEvent(
              new ProgressEvent('progress', { lengthComputable: true, loaded, total: 100 })
            )""", loaded)
            expect(self.page.locator("#processingText")).to_have_text(f"Uploading your audio · {loaded}%")
            expect(self.page.locator("#notice")).to_be_hidden()
            expect(self.page.locator("#analyse")).to_be_disabled()
            self.assertFalse(self.page.evaluate("heldUpload.aborted"))
        self.page.evaluate("heldUpload.upload.dispatchEvent(new Event('load'))")
        expect(self.page.locator("#processingText")).to_have_text("Waiting for upload confirmation")
        self.page.evaluate("""() => {
          heldUpload.status = 202;
          heldUpload.response = { job_id: 'slow-upload', status: 'queued' };
          heldUpload.dispatchEvent(new Event('load'));
        }""")
        expect(self.page.locator("#speakerCount")).to_have_text("2")
        expect(self.page.locator("#analyse")).to_be_enabled()
        self.assertEqual(self.page.evaluate("window.uploadSubmissions"), 1)

    def test_stalled_upload_stops_without_automatically_resubmitting(self) -> None:
        self.pause_clock()
        self.hold_upload()
        self.open()
        self.upload()
        self.page.locator("#analyse").click()
        self.page.clock.run_for(60000)
        self.page.evaluate("""() => heldUpload.upload.dispatchEvent(
          new ProgressEvent('progress', { lengthComputable: true, loaded: 25, total: 100 })
        )""")
        self.page.clock.run_for(60000)
        self.page.evaluate("""() => heldUpload.upload.dispatchEvent(
          new ProgressEvent('progress', { lengthComputable: true, loaded: 25, total: 100 })
        )""")
        self.page.clock.run_for(60001)
        expect(self.page.locator("#noticeText")).to_contain_text("no progress for two minutes")
        expect(self.page.locator("#analyse")).to_be_enabled()
        expect(self.page.locator("#checkResult")).to_be_hidden()
        self.assertTrue(self.page.evaluate("heldUpload.aborted"))
        self.page.clock.run_for(8000)
        self.assertEqual(self.page.evaluate("window.uploadSubmissions"), 1)

    def test_sent_upload_times_out_waiting_for_server_confirmation(self) -> None:
        self.pause_clock()
        self.hold_upload()
        self.open()
        self.upload()
        self.page.locator("#analyse").click()
        self.page.evaluate("heldUpload.upload.dispatchEvent(new Event('load'))")
        self.page.clock.run_for(120001)
        expect(self.page.locator("#noticeText")).to_contain_text("server did not confirm receipt")
        expect(self.page.locator("#analyse")).to_be_enabled()
        self.assertTrue(self.page.evaluate("heldUpload.aborted"))
        self.assertEqual(self.page.evaluate("window.uploadSubmissions"), 1)

    def test_missing_job_finishes_polling_with_a_clear_error(self) -> None:
        self.open()
        self.upload()
        self.page.route("**/jobs/*", lambda route: route.fulfill(
            status=404, json={"detail": "This job has expired."}
        ))
        self.page.locator("#analyse").click()
        expect(self.page.locator("#noticeText")).to_have_text("This job has expired.")
        expect(self.page.locator("#analyse")).to_be_enabled()
        expect(self.page.locator("#checkResult")).to_be_hidden()

    def test_keyboard_tabs_and_empty_file_handling(self) -> None:
        self.open()
        self.page.locator("#uploadTab").focus()
        self.page.keyboard.press("ArrowRight")
        expect(self.page.locator("#recordPanel")).to_be_visible()
        self.page.keyboard.press("ArrowLeft")
        expect(self.page.locator("#uploadPanel")).to_be_visible()
        self.page.locator("#fileInput").set_input_files(
            {"name": "empty.wav", "mimeType": "audio/wav", "buffer": b""}
        )
        expect(self.page.locator("#noticeText")).to_contain_text("empty")
        expect(self.page.locator("#analyse")).to_be_disabled()

    def test_model_setup_errors_leave_audio_preparation_available(self) -> None:
        self.page.route("**/healthz", lambda route: route.fulfill(
            status=503, json={"ok": False, "status": "error", "detail": "Analysis unavailable"}
        ))
        self.page.goto(self.url)
        expect(self.page.locator("#connectionText")).to_have_text("Analysis unavailable")
        self.upload()
        expect(self.page.locator("#audioPreview")).to_be_visible()
        expect(self.page.locator("#analyse")).to_be_disabled()
        expect(self.page.locator("#actionHint")).to_contain_text("still record and preview")
        self.assertFalse(self.page.evaluate("document.documentElement.scrollWidth > innerWidth"))


if __name__ == "__main__":
    unittest.main()
