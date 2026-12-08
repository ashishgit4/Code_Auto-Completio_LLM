# Code Auto-Completion Using an LLM

A local code-completion app that accepts a programming request, incomplete code, or both, and generates a relevant suggestion using Hugging Face Transformers and Streamlit. It uses `Qwen/Qwen2.5-Coder-0.5B-Instruct`; no paid API key is needed.

## Student details

- Name: Ashish Sharma
- Class / section: CSIT-5A
- Roll number: 202401100500046

The complete project report, including setup steps and the full contents of the project files, is `Code_Auto_Completion_Project_Report_Ashish_Sharma.docx`.

The first model use downloads the model from Hugging Face and requires internet access. Later generations run locally on CPU or a compatible CUDA GPU.

## Features

- Accepts a natural-language request, incomplete code/context, or both.
- Supports Python, JavaScript, TypeScript, Java, C#, C++, Go, Rust, SQL, and other text-based languages.
- Displays and downloads the generated suggestion.
- Caches the loaded model while the Streamlit process is running.
- Includes offline tests that mock model inference and do not download model weights.

## Windows setup

Open PowerShell and run:

```powershell
Set-Location 'D:\projects\clgg\Code_Auto-Completio_LLM'
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, allow it for the current PowerShell process and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Run the application

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`. The first completion can take longer while the model downloads and loads.

## Run tests

```powershell
python -m unittest discover -s tests -v
```

## How it works

1. Select the programming language.
2. Describe the desired code, paste incomplete code/context, or provide both.
3. The app combines the input into a prompt for the code model.
4. Transformers generates a bounded number of tokens locally.
5. Review and test the suggestion before using it; generated code may be incomplete, incorrect, or insecure.
