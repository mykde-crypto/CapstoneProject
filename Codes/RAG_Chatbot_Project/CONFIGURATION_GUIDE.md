# Configuration Guide - PDF and Audio Paths

## Overview

The RAG Chatbot now uses **dynamic file discovery** instead of hardcoded file lists. This means:

1. **Files are automatically detected** from configured directories using OS functions
2. **Paths are configurable** - you can easily change them
3. **No code changes needed** - just update the config file

## How It Works

### In `config.py`

```python
# Configurable paths for PDF and Audio directories
PDF_INPUT_PATH = r"C:\temp\pdf"      # Change this to your PDF directory
AUDIO_INPUT_PATH = r"C:\temp\mp3"    # Change this to your MP3 directory

# Function automatically scans directories
PDF_FILES = get_files_from_directory(PDF_INPUT_PATH, '.pdf')
AUDIO_FILES = get_files_from_directory(AUDIO_INPUT_PATH, '.mp3')
```

### How `get_files_from_directory()` Works

1. **Checks if directory exists** - Returns empty list if not found
2. **Lists all files** in the directory using `os.listdir()`
3. **Filters by extension** - Only returns .pdf or .mp3 files
4. **Sorts alphabetically** - Results are consistent
5. **Handles errors gracefully** - Won't crash if directory is missing

## Configuration Steps

### Step 1: Update Paths in `config.py`

Replace the default paths with your actual data directories:

```python
# Example 1: Using your knowledge base
PDF_INPUT_PATH = r"f:\DEMO\AI\Homework4\Knowladge Base\pdf"
AUDIO_INPUT_PATH = r"f:\DEMO\AI\Homework4\Knowladge Base\mp3"

# Example 2: Using temp folders
PDF_INPUT_PATH = r"C:\temp\pdf"
AUDIO_INPUT_PATH = r"C:\temp\mp3"

# Example 3: Using relative paths (from project root)
PDF_INPUT_PATH = r".\data\pdfs"
AUDIO_INPUT_PATH = r".\data\audio"
```

### Step 2: Organize Your Files

Create the directories and place your files:

```
Your Directory Structure:
├── C:\temp\pdf\
│   ├── Part1_RAG_Intro.pdf
│   ├── Part2_Architecture.pdf
│   └── ... more PDFs
│
└── C:\temp\mp3\
    ├── Part1_RAG_Intro.mp3
    ├── Part2_Architecture.mp3
    └── ... more MP3s
```

### Step 3: Run the Project

The system will automatically:
- Scan both directories
- Detect all PDF files → stored in `PDF_FILES`
- Detect all MP3 files → stored in `AUDIO_FILES`
- Process them in alphabetical order

## Advantages of This Approach

✅ **No hardcoding** - Files are auto-discovered  
✅ **Flexible** - Easy to add/remove files without code changes  
✅ **Scalable** - Works with any number of files  
✅ **Safe** - Handles missing directories gracefully  
✅ **Sorted** - Files processed in consistent order  
✅ **Configurable** - Change paths anytime in config.py  

## Example Scenarios

### Scenario 1: Development Environment
```python
PDF_INPUT_PATH = r"C:\Projects\RAG\pdfs"
AUDIO_INPUT_PATH = r"C:\Projects\RAG\audio"
```

### Scenario 2: Production Environment
```python
PDF_INPUT_PATH = r"\\shared\knowledge_base\documents"
AUDIO_INPUT_PATH = r"\\shared\knowledge_base\recordings"
```

### Scenario 3: Homework Submission
```python
PDF_INPUT_PATH = r"f:\DEMO\AI\Homework4\Knowladge Base\pdf"
AUDIO_INPUT_PATH = r"f:\DEMO\AI\Homework4\Knowladge Base\mp3"
```

## Troubleshooting

### Problem: "Directory does not exist"
**Solution:** Check that the paths in config.py are correct and the directories exist

```python
# Before running, verify:
import os
print(os.path.exists(r"C:\temp\pdf"))  # Should print True
```

### Problem: Files not being detected
**Solution:** Check file extensions and directory contents

```python
# In Python console:
import os
files = os.listdir(r"C:\temp\pdf")
print(files)  # See what files are in the directory
```

### Problem: Wrong file order
**Solution:** Files are sorted alphabetically. Rename files if needed:

```
Good naming:
- 01_Introduction.pdf
- 02_Architecture.pdf
- 03_Deployment.pdf

Poor naming:
- intro.pdf
- Architecture.pdf
- Deployment.pdf
```

## How Data Loader Uses These Files

In `data_loader.py`:

```python
# Step 1: config.py auto-discovers files
PDF_FILES = get_files_from_directory(PDF_INPUT_PATH, '.pdf')
# Result: ['Part1_RAG_Intro.pdf', 'Part2_Architecture.pdf']

# Step 2: load_pdfs() uses PDF_FILES
for pdf_file in PDF_FILES:
    file_path = Path(PDF_INPUT_PATH) / pdf_file
    # Loads: C:\temp\pdf\Part1_RAG_Intro.pdf

# Step 3: load_and_transcribe_audio() uses AUDIO_FILES
for audio_file in AUDIO_FILES:
    file_path = Path(AUDIO_INPUT_PATH) / audio_file
    # Loads: C:\temp\mp3\Part1_RAG_Intro.mp3
```

## Summary

The configuration is now:
- **Dynamic** - Files auto-discovered from directories
- **Configurable** - Paths easily changeable in config.py
- **Production-ready** - No code changes needed to process different files
- **Error-tolerant** - Handles missing directories gracefully
