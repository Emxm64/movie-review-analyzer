# Movie Review Analyzer & Translator

A Streamlit application that provides:
1. Zero-shot movie review sentiment analysis
2. Few-shot movie review sentiment analysis
3. English to Spanish translation

## Features

- **Zero-Shot Review Analysis**: Analyzes movie reviews without any examples
- **Few-Shot Review Analysis**: Uses example reviews to better understand context and nuanced opinions
- **English to Spanish Translation**: Translates English text to Spanish using few-shot learning

## Installation

1. Clone the repository:
```bash
git clone https://github.com/YOUR_USERNAME/movie-review-analyzer.git
cd movie-review-analyzer
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Run the Streamlit app:
```bash
streamlit run app.py
```

The application will open in your default web browser. You can then:
- Use the Zero-Shot tab for quick sentiment analysis
- Use the Few-Shot tab for more nuanced analysis with examples
- Use the Translation tab to translate English text to Spanish

## Model

This application uses the Qwen2-0.5B model for both sentiment analysis and translation tasks.

## License

MIT License
