"""
Data Loader Module for RAG Chatbot Project.

This module handles loading and processing data from multiple sources:
- PDF files: extracted using pdfplumber
- Audio files (MP3): transcribed using OpenAI Whisper

Functions:
    - load_pdfs: Load and extract text from PDF files
    - load_and_transcribe_audio: Load MP3 files and transcribe using Whisper
    - combine_knowledge_base: Merge PDF and audio data
"""

import logging
import os
from pathlib import Path
from typing import Dict, List, Tuple
import pdfplumber
import librosa
import soundfile as sf
import whisper
from config import (
    PDF_INPUT_PATH,
    AUDIO_INPUT_PATH,
    PDF_FILES,
    AUDIO_FILES,
    WHISPER_MODEL_SIZE,
    WHISPER_LANGUAGE,
)

# Configure logging
logger = logging.getLogger(__name__)


def load_pdfs() -> Dict[str, str]:
    """
    Load and extract text from all PDF files in the knowledge base.

    Returns:
        Dict[str, str]: Dictionary mapping PDF filename to extracted text.

    Raises:
        FileNotFoundError: If PDF file cannot be found.
        Exception: If PDF parsing fails.
    """
    pdf_data = {}
    pdf_path = Path(PDF_INPUT_PATH)

    logger.info("Starting PDF loading from: %s", pdf_path)

    for pdf_file in PDF_FILES:
        file_path = pdf_path / pdf_file
        try:
            if not file_path.exists():
                logger.error("PDF file not found: %s", file_path)
                raise FileNotFoundError(f"PDF file not found: {file_path}")

            logger.info("Processing PDF: %s", pdf_file)
            extracted_text = ""

            with pdfplumber.open(file_path) as pdf:
                logger.debug(
                    "PDF '%s' has %d pages", pdf_file, len(pdf.pages)
                )
                for page_num, page in enumerate(pdf.pages, 1):
                    text = page.extract_text()
                    if text:
                        extracted_text += (
                            f"\n--- Page {page_num} ---\n{text}"
                        )

            pdf_data[pdf_file] = extracted_text
            logger.info(
                "Successfully extracted %d characters from %s",
                len(extracted_text),
                pdf_file,
            )

        except FileNotFoundError as e:
            logger.error("File not found error: %s", str(e))
            raise
        except Exception as e:
            logger.error("Error processing PDF %s: %s", pdf_file, str(e))
            raise

    logger.info("Successfully loaded %d PDF files", len(pdf_data))
    return pdf_data


def convert_mp3_to_wav(mp3_path: Path) -> Path:
    """
    Convert MP3 file to WAV format for Whisper compatibility.

    Args:
        mp3_path: Path to the MP3 file.

    Returns:
        Path: Path to the converted WAV file.

    Raises:
        FileNotFoundError: If MP3 file cannot be found.
        Exception: If conversion fails.
    """
    try:
        logger.info("Converting MP3 to WAV: %s", mp3_path.name)
        wav_path = mp3_path.with_suffix(".wav")

        # Load MP3 with librosa (automatically handles resampling)
        audio, sr = librosa.load(str(mp3_path), sr=16000)

        # Save as WAV
        sf.write(str(wav_path), audio, sr)
        logger.info("Successfully converted to WAV: %s", wav_path.name)
        return wav_path

    except FileNotFoundError as e:
        logger.error("MP3 file not found: %s", str(e))
        raise
    except Exception as e:
        logger.error("Error converting MP3 to WAV: %s", str(e))
        raise


def load_and_transcribe_audio() -> Dict[str, str]:
    """
    Load and transcribe audio files (MP3) using OpenAI Whisper.

    Returns:
        Dict[str, str]: Dictionary mapping audio filename to transcribed text.

    Raises:
        FileNotFoundError: If audio file cannot be found.
        Exception: If transcription fails.
    """
    audio_data = {}
    audio_path = Path(AUDIO_INPUT_PATH)

    logger.info("Starting audio transcription from: %s", audio_path)
    logger.info("Loading Whisper model: %s", WHISPER_MODEL_SIZE)

    try:
        model = whisper.load_model(WHISPER_MODEL_SIZE)
        logger.info("Whisper model loaded successfully")
    except Exception as e:
        logger.error("Failed to load Whisper model: %s", str(e))
        raise

    for audio_file in AUDIO_FILES:
        file_path = audio_path / audio_file
        try:
            if not file_path.exists():
                logger.error("Audio file not found: %s", file_path)
                raise FileNotFoundError(f"Audio file not found: {file_path}")

            logger.info("Processing audio file: %s", audio_file)

            # Transcribe using Whisper
            result = model.transcribe(
                str(file_path), language=WHISPER_LANGUAGE
            )
            transcribed_text = result["text"]

            audio_data[audio_file] = transcribed_text
            logger.info(
                "Successfully transcribed %s (%d characters)",
                audio_file,
                len(transcribed_text),
            )

        except FileNotFoundError as e:
            logger.error("File not found error: %s", str(e))
            raise
        except Exception as e:
            logger.error(
                "Error processing audio file %s: %s", audio_file, str(e)
            )
            raise

    logger.info("Successfully transcribed %d audio files", len(audio_data))
    return audio_data


def combine_knowledge_base(
    pdf_data: Dict[str, str], audio_data: Dict[str, str]
) -> Dict[str, Tuple[str, str]]:
    """
    Combine PDF and audio data into a unified knowledge base.

    Args:
        pdf_data: Dictionary of PDF content.
        audio_data: Dictionary of transcribed audio content.

    Returns:
        Dict[str, Tuple[str, str]]: Combined knowledge base with
                                    (source_type, content) tuples.
    """
    knowledge_base = {}

    # Add PDF content
    for pdf_file, content in pdf_data.items():
        knowledge_base[pdf_file] = ("pdf", content)

    # Add audio content
    for audio_file, content in audio_data.items():
        knowledge_base[audio_file] = ("audio", content)

    logger.info("Combined knowledge base contains %d sources", len(
        knowledge_base))
    return knowledge_base


def load_knowledge_base() -> Dict[str, Tuple[str, str]]:
    """
    Load complete knowledge base from both PDF and audio sources.

    Returns:
        Dict[str, Tuple[str, str]]: Complete knowledge base.

    Raises:
        Exception: If any source fails to load.
    """
    logger.info("=" * 70)
    logger.info("STARTING KNOWLEDGE BASE LOADING")
    logger.info("=" * 70)

    pdf_data = load_pdfs()
    audio_data = load_and_transcribe_audio()
    knowledge_base = combine_knowledge_base(pdf_data, audio_data)

    logger.info("=" * 70)
    logger.info("KNOWLEDGE BASE LOADING COMPLETED")
    logger.info("Total sources loaded: %d", len(knowledge_base))
    logger.info("=" * 70)

    return knowledge_base
