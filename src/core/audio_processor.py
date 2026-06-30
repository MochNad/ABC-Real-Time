"""
Audio Processor — Real-time audio I/O dengan rolling buffer.
Diadaptasi dari DTLN Real-Time; menggantikan InferenceWorker dengan ABCProcessor.
"""

import queue
import numpy as np
import sounddevice as sd
from scipy.signal import get_window
from threading import Thread, Event
from PyQt6.QtCore import QObject, pyqtSignal

from ..config import SAMPLE_RATE, BLOCK_LEN, BLOCK_SHIFT, WINDOW_TYPE


class AudioProcessor(QObject):
    """
    Kelola audio input/output real-time dan kirim blok ke processor_worker.

    update_signal: (in_buf, out_buf, in_chunk, out_chunk)
    """
    update_signal = pyqtSignal(np.ndarray, np.ndarray, np.ndarray, np.ndarray)

    def __init__(self, input_device, output_device, processor_worker):
        super().__init__()
        self.input_device    = input_device
        self.output_device   = output_device
        self.processor_worker = processor_worker

        self.input_queue  = queue.Queue(maxsize=100)
        self.output_queue = queue.Queue(maxsize=100)

        # Rolling buffers
        self.in_buffer  = np.zeros(BLOCK_LEN, dtype=np.float32)
        self.out_buffer = np.zeros(BLOCK_LEN, dtype=np.float32)

        # WOLA normalization: w[n]^2 + w[n+R]^2 untuk setiap n in [0,R)
        # Hann squared-COLA sum bervariasi 0.5-1.0 (bukan konstan), harus dibagi per-sample
        _win = get_window(WINDOW_TYPE, BLOCK_LEN).astype(np.float32)
        self._norm_const = _win[:BLOCK_SHIFT]**2 + _win[BLOCK_SHIFT:]**2  # (R,) array

        # SNR control (dB)
        self.snr_db = 0.0

        self.running = Event()
        self.thread  = None

    def set_snr_db(self, snr_db: float):
        self.snr_db = np.clip(snr_db, -10.0, 10.0)

    def _add_noise_at_snr(self, signal: np.ndarray, snr_db: float) -> np.ndarray:
        """
        Tambahkan white noise pada SNR target (dB).
        SNR(dB) = 20·log10(RMS_signal / RMS_noise)
        """
        if snr_db == 0.0:
            return signal
        rms_signal = np.sqrt(np.mean(signal ** 2))
        if rms_signal < 1e-10:
            return signal
        rms_noise   = rms_signal / (10 ** (snr_db / 20.0))
        noise       = np.random.randn(len(signal))
        noise      *= rms_noise / (np.sqrt(np.mean(noise ** 2)) + 1e-15)
        return np.clip(signal + noise, -1.0, 1.0)

    def start(self):
        self.running.set()
        self.thread = Thread(target=self._run_loop, daemon=True)
        self.thread.start()
        try:
            self.stream_in = sd.InputStream(
                device=self.input_device,
                samplerate=SAMPLE_RATE,
                blocksize=BLOCK_SHIFT,
                channels=1,
                callback=self._in_callback,
            )
            self.stream_out = sd.OutputStream(
                device=self.output_device,
                samplerate=SAMPLE_RATE,
                blocksize=BLOCK_SHIFT,
                channels=1,
                callback=self._out_callback,
            )
            self.stream_in.start()
            self.stream_out.start()
        except Exception as e:
            print(f"[Audio Error] {e}")
            self.stop()

    def stop(self):
        self.running.clear()
        if hasattr(self, 'stream_in'):
            self.stream_in.close()
        if hasattr(self, 'stream_out'):
            self.stream_out.close()
        if self.thread:
            self.thread.join(1.0)

    def _in_callback(self, indata, frames, time_info, status):
        if status:
            print(status)
        if not self.input_queue.full():
            self.input_queue.put(indata.copy())

    def _out_callback(self, outdata, frames, time_info, status):
        if not self.output_queue.empty():
            outdata[:] = self.output_queue.get()
        else:
            outdata.fill(0)

    def _run_loop(self):
        """Main processing loop — overlap-add."""
        while self.running.is_set():
            try:
                chunk = self.input_queue.get(timeout=0.005)
            except queue.Empty:
                continue

            # Rolling buffer update
            self.in_buffer[:-BLOCK_SHIFT] = self.in_buffer[BLOCK_SHIFT:]
            self.in_buffer[-BLOCK_SHIFT:] = chunk[:BLOCK_SHIFT, 0]

            # Tambahkan noise artificial jika SNR != 0
            if self.snr_db != 0.0:
                mixed = self._add_noise_at_snr(self.in_buffer, self.snr_db)
            else:
                mixed = self.in_buffer

            # Proses melalui ABC/DSP processor
            processed = self.processor_worker.process_block(mixed)

            # Overlap-add output (FR-REC-02)
            # WOLA: processed sudah memiliki synthesis Hann dari istft_frame.
            # Normalisasi per-sample dengan w[n]^2 + w[n+R]^2 (bervariasi 0.5-1.0).
            self.out_buffer[:-BLOCK_SHIFT] = self.out_buffer[BLOCK_SHIFT:]
            self.out_buffer[-BLOCK_SHIFT:] = np.zeros(BLOCK_SHIFT, dtype=np.float32)
            self.out_buffer += processed

            norm_out = self.out_buffer[:BLOCK_SHIFT] / self._norm_const
            out_chunk = norm_out.reshape(-1, 1)
            if not self.output_queue.full():
                self.output_queue.put(out_chunk)

            # Emit: out_buf[:R] = normalized audio (identik dengan apa yang dimainkan speaker)
            out_display = self.out_buffer.copy()
            out_display[:BLOCK_SHIFT] = norm_out
            self.update_signal.emit(
                mixed.copy(),
                out_display,
                chunk[:, 0],
                out_chunk[:, 0],
            )
