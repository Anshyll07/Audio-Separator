# Audio Separator Studio

This project creates a local Python web app where you upload one audio file and get back:

- Demucs stems such as vocals, drums, bass, and other
- A combined background-music-only file with vocals removed
- Separate speaker tracks and clips
- A background-voices-only file when multiple speakers are detected
- A denoised file plus an estimated background-noise residue

## Important reality check

No current open-source model can perfectly split **every single sound source** in a complex recording.
This app combines a few practical techniques so you can still break one file into useful layers:

- `Demucs` for music/source separation
- `pyannote.audio` for speaker diarization
- `noisereduce` for denoising and residual-noise estimation

## Recommended Python version

Use **Python 3.10 or 3.11**.

You currently have Python 3.13 on this machine, and some of the required audio ML packages may fail to install on it.
If that happens, create a Python 3.11 virtual environment and install the dependencies there.

## Install

```bash
pip install -r requirements.txt
```

## Hugging Face token

Speaker separation needs a Hugging Face token with access to the `pyannote/speaker-diarization-3.1` model.

You can either:

- paste the token into the app UI, or
- set `HF_TOKEN` in your environment before launching
`[This might turn the processing time 3 or 4 times than the normal]`

## Run

```bash
python app.py
```

Then open the local Gradio URL shown in the terminal, upload your audio file, and download the generated tracks.
