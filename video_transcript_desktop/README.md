# Video Transcript Desktop App

A Windows desktop application for extracting audio from video files and generating Thai, English, or mixed Thai/English transcripts with segment-level timestamps.

## Features

- Import `.mp4`, `.mov`, `.mkv`, and `.avi` videos
- Copy imported videos into a temporary workspace
- Extract mono 16 kHz WAV audio with `ffmpeg`
- Transcribe locally with `faster-whisper`
- Support automatic language detection, Thai, and English
- Normalize or boost audio before transcription
- Tune VAD sensitivity and silence splitting
- Retry automatically without VAD when too few speech segments are found
- Add glossary/context through an initial prompt
- Correct common transcription mistakes with post-processing replacement rules
- Translate transcript text from Thai to English or English to Thai
- Convert Thai digit characters `๐-๙` to ASCII digits `0-9` automatically
- Display segment number, start time, end time, original text, and translated text
- Edit transcript and translated text in the table before export
- Preview the transcript and translation in the app
- Show a processing log for progress and error details
- Cancel long-running transcription jobs at safe checkpoints
- Export TXT, SRT, VTT, CSV, and JSON as either original text or translated text

## Requirements

- Windows 10 or Windows 11
- Python 3.11 or newer
- PyCharm
- `ffmpeg` available on PATH
- Internet access for the first faster-whisper model download
- Internet access for text translation through `deep-translator`

## Install ffmpeg on Windows

Option 1: Install with winget:

```powershell
winget install Gyan.FFmpeg
```

Option 2: Manual install:

1. Download a Windows ffmpeg build from https://www.gyan.dev/ffmpeg/builds/
2. Extract it, for example to `C:\ffmpeg`
3. Add `C:\ffmpeg\bin` to your Windows `Path` environment variable
4. Restart PyCharm and any open terminal windows
5. Confirm installation:

```powershell
ffmpeg -version
```

## Create and activate a virtual environment

From the project folder:

```powershell
cd D:\Python\PythonProject\Speech2text\video_transcript_desktop
py -3.11 -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
```

If Python 3.11 is not installed but a newer supported version is available, use it instead:

```powershell
py -3.13 -m venv .venv
```

## Install dependencies

```powershell
pip install -r requirements.txt
```

The first transcription may take longer because `faster-whisper` downloads the selected model.

## Run from terminal

```powershell
cd D:\Python\PythonProject\Speech2text\video_transcript_desktop
.\.venv\Scripts\activate
python main.py
```

## Run from PyCharm

1. Open `D:\Python\PythonProject\Speech2text\video_transcript_desktop` in PyCharm.
2. Configure the interpreter to use `.venv\Scripts\python.exe`.
3. Open `main.py`.
4. Click Run.

## Basic workflow

1. Click `Open Video`.
2. Choose `.mp4`, `.mov`, `.mkv`, or `.avi`.
3. Select model, device, language, audio, VAD, and translation settings.
4. Use `Translation`:
   - `No translation` for transcript only
   - `Thai to English` to show/export English translation
   - `English to Thai` to show/export Thai translation
5. Keep `Normalize audio before transcription` enabled for quiet or uneven audio.
6. If speech is missing, lower `VAD threshold`, enable `Retry without VAD`, or turn off `Enable VAD filtering`.
7. Add glossary terms in `Glossary prompt` if the video contains domain words.
8. Add correction rules in `Replacements` for common mistakes.
9. Click `Start Transcription`.
10. Review the segment table, transcript preview, translation column, and processing log.
11. Enable `Edit transcript/translation before export` if you need to fix transcript or translation text.
12. Double-click cells in the `Text` or `Translation` columns and edit the text.
13. In the export area, choose `Original transcript` or `Translated transcript (Thai/English)`.
14. Export as TXT, SRT, VTT, CSV, or JSON.

## Audio and VAD options

The app includes a Thai help panel named `คำอธิบายฟังก์ชัน` inside the left options panel.

Use these options when some spoken sentences are not detected:

- `Normalize audio before transcription`: uses ffmpeg loudness normalization before Whisper receives the audio.
- `Audio gain`: adds extra volume. Try `+3 dB` to `+6 dB` for quiet speech. Too much gain can distort audio.
- `Enable VAD filtering`: removes silence/noise before transcription. If real speech disappears, disable it.
- `VAD threshold`: lower values keep more quiet speech. Try `0.30` to `0.40` when speech is soft.
- `VAD silence`: controls how much silence is needed before splitting speech into a new segment.
- `Retry without VAD if too few segments`: automatically runs a second pass without VAD when the first pass finds fewer segments than `Retry below segments`.
- `Retry below segments`: the segment-count trigger for the automatic no-VAD retry.

## Digit normalization

Thai digit characters are converted automatically before display and export:

```text
ราคา ๑๒๓ บาท -> ราคา 123 บาท
```

This applies to transcript text, translated text, manual edits, TXT, SRT, VTT, CSV, and JSON exports. Thai number words such as `หนึ่ง`, `สอง`, `สาม` are not changed.

## Glossary prompt

Use the glossary prompt to bias faster-whisper toward important words. This is useful for Thai technical terms, names, brands, and vocabulary that small models often spell phonetically.

Example:

```text
Important words: เอกภพ, กาแล็กซี, จักรวาล, หลุมดำ, บิกแบง, ดาวฤกษ์
```

For mostly Thai videos, use:

```text
Language: thai
Model: medium or large-v3
Device: cuda
```

## Post-processing replacements

Use replacements for predictable mistakes after transcription. Enter one rule per line:

```text
เอกกะพบ => เอกภพ
แกแล็คซี่ => กาแล็กซี
บิ๊กแบง => บิกแบง
```

Both `=>` and `->` are accepted. Replacement rules are literal and run in order before translation, table preview, and exports are updated.

## Translation

Translation is selected before transcription in the `Translation` dropdown.

```text
No translation
Thai to English
English to Thai
```

The app first transcribes the original speech, then translates each transcript segment as text. The translated result appears in the `Translation` table column and under each segment in the preview.

Exports contain one selected text language at a time:

```text
Original transcript
Translated transcript (English)
Translated transcript (Thai)
```

TXT, SRT, VTT, CSV, and JSON exports use the selected export text only. They do not mix Thai and English in the same file.

Text translation uses `deep-translator`, so it requires internet access. If translation fails, run again with `Translation: No translation` to generate the original transcript only.

## Editing before export

After transcription finishes, enable:

```text
Edit transcript/translation before export
```

Then double-click a cell in the `Text` or `Translation` column. Edits update the preview immediately and are used by TXT, SRT, VTT, CSV, and JSON exports.

Timestamp and segment number columns are read-only.

## Troubleshooting

### ffmpeg not found

Install ffmpeg and add its `bin` folder to PATH. Restart PyCharm after changing PATH. Test with:

```powershell
ffmpeg -version
```

### CUDA not available

Use `Device: cpu` or `Device: auto`. CUDA requires a compatible NVIDIA GPU, NVIDIA drivers, CUDA-compatible runtime libraries, and a compatible `ctranslate2` installation. CPU mode is slower but simpler and reliable.

In this app, `Device: auto` intentionally runs on CPU for a stable Windows default. Select `cuda` only after CUDA/cuDNN are installed and working.

The project requirements include NVIDIA CUDA 12 runtime packages for Windows:

```text
nvidia-cublas-cu12
nvidia-cudnn-cu12
nvidia-cuda-nvrtc-cu12
```

The app adds those DLL directories from `.venv` at runtime, so you do not need to install the full CUDA Toolkit just to run faster-whisper on GPU.

Test GPU model loading with:

```powershell
.\.venv\Scripts\python.exe -c "from src.transcription import configure_cuda_runtime_paths; configure_cuda_runtime_paths(); from faster_whisper import WhisperModel; WhisperModel('tiny', device='cuda', compute_type='float16'); print('CUDA OK')"
```

### Model download issues

The first run downloads the selected faster-whisper model. Check your internet connection and proxy/firewall settings. Try the `tiny` or `base` model first because the download is smaller.

### Translation fails

Translation uses an online translation provider through `deep-translator`. Check your internet connection. If the service blocks or rate-limits requests, wait and retry, or run transcription with `Translation: No translation`.

### Cancel does not stop immediately

The app cancels at safe checkpoints during ffmpeg extraction, segment processing, and translation. If faster-whisper is loading a model, cancellation may complete after that load step returns.

### Unsupported file format

Only `.mp4`, `.mov`, `.mkv`, and `.avi` are accepted. Convert other formats to one of these containers before importing.

### Out of memory

Use a smaller model such as `tiny`, `base`, or `small`. On CPU, larger models can be slow and memory intensive.
