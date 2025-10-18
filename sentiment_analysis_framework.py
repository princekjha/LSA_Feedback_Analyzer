# !pip install transformers huggingface_hub openpyxl bertopic torch accelerate -q

# --- Essential Imports ---
import json
import pandas as pd
import numpy as np
import re
from typing import List, Dict, Any, Union, Tuple
import os
import io
from io import StringIO, BytesIO
import warnings
from datetime import datetime
warnings.filterwarnings('ignore')

# NLP & ML Imports
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer
from bertopic import BERTopic
from umap import UMAP
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.cluster import KMeans
import torch

# Reporting & Visualization
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_style("whitegrid")

# --- NLTK and Environment Setup ---
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

try:
    NLTK_STOPWORDS = set(stopwords.words('english'))
    print("✅ NLTK Resources Downloaded/Verified.")
except Exception as e:
    print(f"⚠️ NLTK setup issue: {e}. Using empty stopwords list.")
    NLTK_STOPWORDS = set()

# --- GPU Detection and Configuration ---
def setup_device():
    """Detects and configures the best available device (GPU/CPU)."""
    if torch.cuda.is_available():
        device = 0
        device_name = torch.cuda.get_device_name(0)
        print(f"✅ GPU Detected: {device_name}")
        print(f"   CUDA Version: {torch.version.cuda}")
        print(f"   Available GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        torch.cuda.empty_cache()
        return device, "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
        print("✅ Apple MPS (Metal) GPU Detected")
        return device, "mps"
    else:
        device = -1
        print("⚠️ No GPU detected. Using CPU (slower performance expected)")
        return device, "cpu"

DEVICE, DEVICE_TYPE = setup_device()

# Check for Colab Upload Tool
try:
    from google.colab import files
    COLAB_ENV = True
    print("✅ Google Colab environment detected")
except ImportError:
    COLAB_ENV = False
    print("⚠️ Running outside Colab. File upload will use mock data.")

# --- Helper Functions for User Interaction ---
def interactive_column_selection(df: pd.DataFrame, initial_guess: str) -> str:
    """Prompts the user to select the correct feedback column from string columns."""
    string_cols = df.select_dtypes(include=['object']).columns.tolist()

    if not string_cols:
        raise ValueError("No string (text) columns found in the dataset for analysis.")

    print("\n" + "="*80)
    print("ANALYSIS CONFIGURATION REQUIRED")
    print(f"Initial Column Guess: '{initial_guess}'")
    print("="*80)
    print("Please confirm the **ACTUAL** feedback column name from the list below:")

    for i, col in enumerate(string_cols):
        sample = df[col].astype(str).dropna().iloc[0] if not df[col].empty and not df[col].dropna().empty else 'N/A'
        print(f"  [{i}] {col} (Sample: '{sample[:50]}...')")

    while True:
        try:
            choice = input(f"\nEnter the number corresponding to the feedback column (e.g., 0): ")
            choice_index = int(choice)
            if 0 <= choice_index < len(string_cols):
                selected_col = string_cols[choice_index]
                if selected_col != initial_guess:
                    print(f"✅ Confirmation: Analysis will use column '{selected_col}'.")
                return selected_col
            else:
                print("Invalid number. Please select a number from the list.")
        except ValueError:
            print("Invalid input. Please enter a number.")

def interactive_analysis_selection() -> Dict[str, bool]:
    """Prompts the user to select which analyses to run."""
    print("\n" + "="*80)
    print("ANALYSIS SELECTION")
    print("="*80)

    analysis_map = {
        "Sentiment Analysis": True,
        "Emotion Detection": True,
        "Topic Modeling": True,
        "Fallback Reasoning": True
    }

    print("Which analyses would you like to run (y/n)?")
    for analysis, default in analysis_map.items():
        while True:
            prompt = f"  - Run {analysis}? (Current: {'Y' if default else 'N'}) [y/n]: "
            user_input = input(prompt).strip().lower()
            if user_input in ('y', 'yes', 'n', 'no', ''):
                if user_input == 'n' or user_input == 'no':
                    analysis_map[analysis] = False
                elif user_input in ('y', 'yes'):
                    analysis_map[analysis] = True
                break
            else:
                print("Invalid input. Please enter 'y' or 'n'.")

    return analysis_map

# --- 1. DYNAMIC CONFIGURATION CLASS ---
class AnalysisConfig:
    """Centralized, dynamic configuration for the entire framework."""
    def __init__(self, **kwargs):
        self.FEEDBACK_COLUMN_KEYS: List[str] = ['feedback', 'comment', 'review', 'text', 'response']
        self.BATCH_SIZE: int = 32 if DEVICE_TYPE == "cuda" else 16
        self.SENTIMENT_MODEL: str = "distilbert-base-uncased-finetuned-sst-2-english"
        self.ZERO_SHOT_MODEL: str = "facebook/bart-large-mnli"
        self.EMOTION_LABELS: List[str] = ['anger', 'joy', 'sadness', 'surprise', 'disappointment', 'satisfaction']
        self.FALLBACK_MODEL: str = "gpt2"
        self.CONFIDENCE_THRESHOLD: float = 0.70
        self.INSIGHT_TONE: str = "Executive Leadership Report"
        self.TOP_N_REPORT: int = 10
        self.CLEANING_PIPELINE: List[str] = ['lower', 'url_remove', 'punct_remove', 'stopword_remove']
        self.LLM_MODEL: str = "gpt2"
        self.MAX_REASONING_TOKENS: int = 30
        self.REASONING_BATCH_SIZE: int = 16 if DEVICE_TYPE == "cuda" else 8  # Increased batch size
        self.MAX_PROMPT_LENGTH: int = 200
        self.USE_FP16: bool = DEVICE_TYPE == "cuda"

        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)

# --- 2. CORE ANALYSIS FRAMEWORK STRUCTURE ---
class FeedbackAnalyzer:
    """The main class orchestrating the modular analysis workflow."""
    def __init__(self, config: AnalysisConfig):
        self.config = config
        self.df: pd.DataFrame = pd.DataFrame()
        self.aggregation_metrics: Dict[str, Any] = {}
        self.device = DEVICE
        self.device_type = DEVICE_TYPE
        self._initialize_modules()

    def _initialize_modules(self):
        """Initializes all required analytical pipelines with GPU support."""
        print("\n--- Initializing Analysis Modules ---")
        print(f"Target Device: {self.device_type.upper()} (device={self.device})")

        # 1. Sentiment Pipeline
        try:
            self.sentiment_pipe = pipeline(
                "sentiment-analysis",
                model=self.config.SENTIMENT_MODEL,
                return_all_scores=True,
                device=self.device,
                torch_dtype=torch.float16 if self.config.USE_FP16 else torch.float32
            )
            print("✅ Sentiment Pipeline loaded on", self.device_type.upper())
        except Exception as e:
            print(f"❌ Sentiment Pipeline initialization failed: {e}")
            self.sentiment_pipe = None

        # 2. Zero-Shot Classification Pipeline
        try:
            self.zero_shot_pipe = pipeline(
                "zero-shot-classification",
                model=self.config.ZERO_SHOT_MODEL,
                device=self.device,
                torch_dtype=torch.float16 if self.config.USE_FP16 else torch.float32
            )
            print("✅ Zero-Shot Classification Pipeline loaded on", self.device_type.upper())
        except Exception as e:
            print(f"❌ Zero-Shot Pipeline initialization failed: {e}")
            self.zero_shot_pipe = None

        # 3. BERTopic with GPU-accelerated embeddings
        try:
            print("Initializing BERTopic with GPU-accelerated embeddings...")
            umap_model = UMAP(
                n_neighbors=15,
                n_components=5,
                min_dist=0.0,
                metric='cosine',
                random_state=42,
                low_memory=False
            )
            
            embedding_model_name = "sentence-transformers/all-MiniLM-L6-v2"
            
            self.topic_model = BERTopic(
                verbose=False,
                umap_model=umap_model,
                embedding_model=embedding_model_name,
                calculate_probabilities=False
            )
            print("✅ Topic Model ready (embeddings will use", self.device_type.upper(), ")")
        except Exception as e:
            print(f"❌ BERTopic initialization failed: {e}")
            self.topic_model = None

        # 4. LLM Reasoning Pipeline
        try:
            print(f"Loading Fallback LLM ({self.config.LLM_MODEL}) to {self.device_type.upper()}...")
            self.llm_tokenizer = AutoTokenizer.from_pretrained(self.config.LLM_MODEL)
            if self.llm_tokenizer.pad_token is None:
                self.llm_tokenizer.pad_token = self.llm_tokenizer.eos_token

            self.llm_model = AutoModelForCausalLM.from_pretrained(
                self.config.LLM_MODEL,
                torch_dtype=torch.float16 if self.config.USE_FP16 else torch.float32
            )
            
            if self.device_type == "cuda":
                self.llm_model = self.llm_model.to("cuda")
            elif self.device_type == "mps":
                self.llm_model = self.llm_model.to("mps")
            else:
                self.llm_model = self.llm_model.to("cpu")

            self.reasoning_pipe = pipeline(
                "text-generation",
                model=self.llm_model,
                tokenizer=self.llm_tokenizer,
                device=self.device,
                pad_token_id=self.llm_tokenizer.eos_token_id
            )
            self.llm_enabled = True
            print("✅ Fallback LLM loaded on", self.device_type.upper())
        except Exception as e:
            print(f"❌ Fallback LLM initialization failed: {e}")
            self.llm_enabled = False
            self.reasoning_pipe = None

        if self.device_type == "cuda":
            torch.cuda.empty_cache()
            print(f"GPU Memory allocated: {torch.cuda.memory_allocated(0) / 1e9:.2f} GB")

    def ingest_data(self, source: Union[str, StringIO, BytesIO], source_type: str = 'csv', **kwargs) -> str:
        """Loads data using the appropriate pandas function."""
        print(f"\n--- Step 2: Ingesting data from {source_type} ---")
        
        if source_type == 'csv' or source_type == 'txt':
            self.df = pd.read_csv(source, **kwargs)
        elif source_type in ['excel', 'xlsx', 'xls']:
            self.df = pd.read_excel(source, **kwargs)
        else:
            raise ValueError("Unsupported source type or format.")

        potential_cols = [col for col in self.df.columns if any(k in col.lower() for k in self.config.FEEDBACK_COLUMN_KEYS)]

        if potential_cols:
            initial_guess_col = potential_cols[0]
        else:
            object_cols = self.df.select_dtypes(include=['object']).columns
            if object_cols.empty:
                raise ValueError("No text columns found for analysis.")
            col_lengths = {col: self.df[col].astype(str).str.len().mean() for col in object_cols}
            initial_guess_col = max(col_lengths, key=col_lengths.get)

        print(f"✅ Data Ingested ({len(self.df)} rows). Initial feedback column guess: '{initial_guess_col}'.")
        return initial_guess_col

    def _apply_preprocessing(self, text: str) -> str:
        """Applies configurable cleaning pipeline."""
        if not isinstance(text, str):
            return ""
        text = str(text)
        
        if 'lower' in self.config.CLEANING_PIPELINE:
            text = text.lower()
        if 'url_remove' in self.config.CLEANING_PIPELINE:
            text = re.sub(r'http\S+|www\S+|@\S+', '', text)
        if 'punct_remove' in self.config.CLEANING_PIPELINE:
            text = re.sub(r'[^a-z\s]', '', text)
        
        tokens = word_tokenize(text)
        
        if 'stopword_remove' in self.config.CLEANING_PIPELINE:
            tokens = [w for w in tokens if w not in NLTK_STOPWORDS and len(w) > 1]
        
        return " ".join(tokens)

    def preprocess_data(self):
        """Cleans and tokenizes the feedback column."""
        if self.df.empty:
            raise RuntimeError("Data not ingested. Run ingest_data first.")

        print("\n--- Step 3: Preprocessing Layer ---")
        self.df['Original_Feedback'] = self.df['Original_Feedback'].fillna('').astype(str)
        self.df['Cleaned_Feedback'] = self.df['Original_Feedback'].apply(self._apply_preprocessing)
        
        # Add text length metrics
        self.df['Feedback_Length'] = self.df['Original_Feedback'].str.len()
        self.df['Word_Count'] = self.df['Original_Feedback'].str.split().str.len()
        
        print("✅ Preprocessing Complete. Cleaned_Feedback column created.")

    def analyze_sentiment(self):
        """Performs GPU-accelerated Sentiment Analysis."""
        if self.df.empty:
            raise RuntimeError("Data not ingested.")

        if self.sentiment_pipe is None:
            print("⚠️ Skipping Sentiment Analysis: Pipeline failed to initialize.")
            self.df['Sentiment'] = 'N/A'
            self.df['Sentiment_Confidence'] = 0.0
            return

        print(f"\n--- Step 4: Sentiment Analysis (Batch Size: {self.config.BATCH_SIZE}) ---")
        
        is_valid = self.df['Original_Feedback'].apply(lambda x: isinstance(x, str) and len(x.strip()) > 0)
        valid_indices = self.df[is_valid].index
        valid_texts = self.df.loc[valid_indices, 'Original_Feedback'].tolist()

        if not valid_texts:
            print("⚠️ No valid feedback texts found. Skipping.")
            self.df['Sentiment'] = 'NEUTRAL'
            self.df['Sentiment_Confidence'] = 1.0
            return

        results = self.sentiment_pipe(valid_texts, batch_size=self.config.BATCH_SIZE)

        def extract_sentiment(res):
            best = max(res, key=lambda x: x['score'])
            return best['label'], best['score']

        sentiment_data = [extract_sentiment(r) for r in results]
        temp_df = pd.DataFrame(sentiment_data, columns=['Sentiment', 'Sentiment_Confidence'], index=valid_indices)

        self.df = self.df.drop(columns=['Sentiment', 'Sentiment_Confidence'], errors='ignore')
        self.df = self.df.join(temp_df).fillna({'Sentiment': 'NEUTRAL', 'Sentiment_Confidence': 1.0})

        if self.device_type == "cuda":
            torch.cuda.empty_cache()

        print("✅ Sentiment Analysis Complete.")

    def analyze_emotion(self):
        """Performs GPU-accelerated Emotion Detection."""
        if self.df.empty:
            raise RuntimeError("Data not ingested.")

        if self.zero_shot_pipe is None:
            print("⚠️ Skipping Emotion Detection: Pipeline failed to initialize.")
            self.df['Emotion'] = 'N/A'
            self.df['Emotion_Confidence'] = 0.0
            return

        print(f"\n--- Step 5: Emotion Detection (Batch Size: {self.config.BATCH_SIZE}) ---")

        valid_indices = self.df[self.df['Original_Feedback'].apply(lambda x: isinstance(x, str) and len(x.strip()) > 0)].index
        valid_texts = self.df.loc[valid_indices, 'Original_Feedback'].tolist()

        if not valid_texts:
            self.df['Emotion'] = 'N/A'
            self.df['Emotion_Confidence'] = 0.0
            return

        results = self.zero_shot_pipe(
            valid_texts,
            self.config.EMOTION_LABELS,
            multi_label=False,
            batch_size=self.config.BATCH_SIZE
        )

        temp_df = pd.DataFrame({
            'Emotion': [r['labels'][0] for r in results],
            'Emotion_Confidence': [r['scores'][0] for r in results]
        }, index=valid_indices)

        self.df = self.df.drop(columns=['Emotion', 'Emotion_Confidence'], errors='ignore')
        self.df = self.df.join(temp_df).fillna({'Emotion': 'N/A', 'Emotion_Confidence': 0.0})
        
        if self.device_type == "cuda":
            torch.cuda.empty_cache()
        
        print("✅ Emotion Detection Complete.")

    def analyze_topics(self):
        """Performs Topic Modeling with GPU-accelerated embeddings."""
        if self.df.empty:
            raise RuntimeError("Data not ingested.")

        if self.topic_model is None:
            print("⚠️ Skipping Topic Modeling: Model failed to initialize.")
            self.df['Topic_ID'] = -1
            self.df['Topic_Name'] = 'N/A'
            return

        print(f"\n--- Step 6: Dynamic Topic Discovery ---")
        documents = self.df['Original_Feedback'].tolist()
        N = len(documents)

        if N < 15:
            print("Using TF-IDF + KMeans fallback (dataset too small).")
            self.topic_model_fallback = TfidfVectorizer(max_df=0.95, min_df=1, stop_words='english')
            n_clusters = max(2, min(5, N // 2))
            X = self.topic_model_fallback.fit_transform(self.df['Cleaned_Feedback'])
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init='auto').fit(X)
            self.df['Topic_ID'] = kmeans.labels_
            feature_names = self.topic_model_fallback.get_feature_names_out()
            topic_names = {
                i: f"Cluster_{i}: {'_'.join([feature_names[j] for j in kmeans.cluster_centers_[i].argsort()[-3:][::-1]])}"
                for i in range(n_clusters)
            }
            self.df['Topic_Name'] = self.df['Topic_ID'].map(topic_names)
        else:
            print("Using BERTopic with GPU-accelerated embeddings...")
            documents_for_topic = self.df['Original_Feedback'].dropna().tolist()
            
            if not documents_for_topic:
                print("⚠️ No valid feedback texts for Topic Modeling.")
                self.df['Topic_ID'] = -1
                self.df['Topic_Name'] = 'N/A'
                return

            topics, _ = self.topic_model.fit_transform(documents_for_topic)

            self.df['Topic_ID'] = -1
            self.df['Topic_Name'] = 'Outlier/Misc'

            valid_indices = self.df['Original_Feedback'].dropna().index
            topic_map = self.topic_model.get_topic_info().set_index('Topic')['Name'].to_dict()
            self.df.loc[valid_indices, 'Topic_ID'] = topics
            self.df.loc[valid_indices, 'Topic_Name'] = self.df.loc[valid_indices, 'Topic_ID'].map(
                lambda x: topic_map.get(x, 'Outlier/Misc')
            )

        if self.device_type == "cuda":
            torch.cuda.empty_cache()
        
        print("✅ Topic Identification Complete.")

    def apply_fallback_reasoning(self):
        """Applies GPU-accelerated LLM reasoning with optimized batching."""
        if self.df.empty:
            raise RuntimeError("Data not ingested.")

        if not self.llm_enabled or self.reasoning_pipe is None:
            print("⚠️ Skipping reasoning: LLM failed to initialize.")
            self.df['Fallback_Reasoning'] = 'LLM Disabled/Failed'
            return

        print(f"\n--- Step 7: Fallback Reasoning Layer (Batch Size: {self.config.REASONING_BATCH_SIZE}) ---")

        if 'Sentiment_Confidence' not in self.df.columns or 'Emotion_Confidence' not in self.df.columns:
            self.df['Fallback_Reasoning'] = 'N/A'
            print("⚠️ Skipping reasoning: Sentiment/Emotion data not found.")
            return

        ambiguous_mask = (
            (self.df['Sentiment_Confidence'] < self.config.CONFIDENCE_THRESHOLD) |
            (self.df['Emotion_Confidence'] < self.config.CONFIDENCE_THRESHOLD)
        )

        if 'Fallback_Reasoning' not in self.df.columns:
            self.df['Fallback_Reasoning'] = 'Confidence High'

        self.df['Fallback_Reasoning'] = np.where(ambiguous_mask, '', 'Confidence High')

        ambiguous_df = self.df[ambiguous_mask].copy()
        total_ambiguous_count = len(ambiguous_df)

        if total_ambiguous_count == 0:
            print("✅ Fallback Reasoning Complete (No ambiguous data).")
            return

        print(f"Processing {total_ambiguous_count} ambiguous records via LLM...")

        ambiguous_df['Analysis_Summary'] = ambiguous_df.apply(
            lambda row: f"Sentiment: {row['Sentiment']} ({row['Sentiment_Confidence']:.2f}), Emotion: {row['Emotion']}",
            axis=1
        )

        def construct_prompt(row):
            feedback_text = row['Original_Feedback'][:self.config.MAX_PROMPT_LENGTH]
            return (
                f"Feedback: '{feedback_text}'. "
                f"Analysis: {row['Analysis_Summary']}. "
                f"Explain conflict in 1 sentence:"
            )

        prompts = ambiguous_df.apply(construct_prompt, axis=1).tolist()
        batch_size = self.config.REASONING_BATCH_SIZE
        generated_reasons = []

        total_batches = (len(prompts) + batch_size - 1) // batch_size
        print(f"Total batches to process: {total_batches}")

        for i in range(0, len(prompts), batch_size):
            batch_prompts = prompts[i:i + batch_size]
            batch_num = i // batch_size + 1

            print(f"   -> Batch {batch_num}/{total_batches} ({len(batch_prompts)} records)", end='')

            try:
                if self.device_type == "cuda":
                    torch.cuda.empty_cache()

                results = self.reasoning_pipe(
                    batch_prompts,
                    max_new_tokens=self.config.MAX_REASONING_TOKENS,
                    do_sample=False,
                    num_return_sequences=1,
                    return_full_text=False,
                    truncation=True,
                    padding=True,
                    pad_token_id=self.llm_tokenizer.eos_token_id
                )

                batch_reasons = [
                    res[0]['generated_text'].split('.')[0].strip() + '.'
                    if res and res[0]['generated_text'] else 'LLM Error.'
                    for res in results
                ]
                generated_reasons.extend(batch_reasons)
                print(" ✓")

            except Exception as e:
                print(f" ✗ Error: {str(e)[:50]}")
                generated_reasons.extend(['Processing Error.'] * len(batch_prompts))

        self.df.loc[ambiguous_df.index, 'Fallback_Reasoning'] = generated_reasons

        if self.device_type == "cuda":
            torch.cuda.empty_cache()

        print("✅ Fallback Reasoning Complete.")

    def _convert_to_json_serializable(self, obj: Any) -> Any:
        """Converts non-JSON-serializable objects to serializable formats."""
        if isinstance(obj, dict):
            return {key: self._convert_to_json_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_to_json_serializable(item) for item in obj]
        elif isinstance(obj, (pd.Timestamp, pd.DatetimeIndex)):
            return obj.isoformat()
        elif isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif pd.isna(obj):
            return None
        else:
            return obj

    def _generate_advanced_insights(self) -> Dict[str, Any]:
        """Generates comprehensive executive-level insights with multi-dimensional analysis."""
        print("\n--- Generating Advanced Leadership Insights ---")
        
        insights = {}
        
        # 1. SENTIMENT TREND ANALYSIS
        insights['sentiment_overview'] = {
            'dominant_sentiment': self.df['Sentiment'].mode()[0] if not self.df['Sentiment'].mode().empty else 'N/A',
            'sentiment_distribution': self.df['Sentiment'].value_counts(normalize=True).mul(100).round(2).to_dict(),
            'average_confidence': float(self.df['Sentiment_Confidence'].mean()),
            'high_confidence_percentage': float((self.df['Sentiment_Confidence'] >= 0.8).sum() / len(self.df) * 100)
        }
        
        # 2. EMOTION-SENTIMENT CORRELATION MATRIX
        emotion_sentiment_matrix = pd.crosstab(
            self.df['Emotion'], 
            self.df['Sentiment'], 
            normalize='index'
        ).mul(100).round(2).to_dict()
        insights['emotion_sentiment_correlation'] = emotion_sentiment_matrix
        
        # 3. TOPIC-BASED DEEP DIVE
        topic_analysis = {}
        for topic in self.df['Topic_Name'].unique():
            if topic in ['N/A', 'Outlier/Misc']:
                continue
            topic_data = self.df[self.df['Topic_Name'] == topic]
            topic_analysis[topic] = {
                'volume': int(len(topic_data)),
                'percentage_of_total': float(len(topic_data) / len(self.df) * 100),
                'sentiment_breakdown': topic_data['Sentiment'].value_counts(normalize=True).mul(100).round(2).to_dict(),
                'dominant_emotion': topic_data['Emotion'].mode()[0] if not topic_data['Emotion'].mode().empty else 'N/A',
                'avg_sentiment_confidence': float(topic_data['Sentiment_Confidence'].mean()),
                'avg_word_count': float(topic_data['Word_Count'].mean()),
                'negative_percentage': float((topic_data['Sentiment'] == 'NEGATIVE').sum() / len(topic_data) * 100)
            }
        insights['topic_deep_dive'] = dict(sorted(topic_analysis.items(), key=lambda x: x[1]['volume'], reverse=True))
        
        # 4. CRITICAL ISSUES IDENTIFICATION (High Priority Items)
        critical_feedback = self.df[
            (self.df['Sentiment'] == 'NEGATIVE') & 
            (self.df['Sentiment_Confidence'] >= 0.75)
        ].copy()
        
        if len(critical_feedback) > 0:
            insights['critical_issues'] = {
                'total_count': int(len(critical_feedback)),
                'percentage_of_total': float(len(critical_feedback) / len(self.df) * 100),
                'top_emotions_in_critical': critical_feedback['Emotion'].value_counts().head(5).to_dict(),
                'topics_requiring_immediate_attention': critical_feedback['Topic_Name'].value_counts().head(5).to_dict(),
                'sample_critical_feedback': critical_feedback.head(5)[['Original_Feedback', 'Sentiment_Confidence', 'Emotion', 'Topic_Name']].to_dict('records')
            }
        else:
            insights['critical_issues'] = {'total_count': 0, 'note': 'No high-confidence negative feedback detected'}
        
        # 5. POSITIVE MOMENTUM ANALYSIS
        positive_feedback = self.df[
            (self.df['Sentiment'] == 'POSITIVE') & 
            (self.df['Sentiment_Confidence'] >= 0.75)
        ].copy()
        
        if len(positive_feedback) > 0:
            insights['positive_momentum'] = {
                'total_count': int(len(positive_feedback)),
                'percentage_of_total': float(len(positive_feedback) / len(self.df) * 100),
                'top_emotions_in_positive': positive_feedback['Emotion'].value_counts().head(5).to_dict(),
                'topics_driving_satisfaction': positive_feedback['Topic_Name'].value_counts().head(5).to_dict(),
                'sample_positive_feedback': positive_feedback.head(3)[['Original_Feedback', 'Sentiment_Confidence', 'Emotion', 'Topic_Name']].to_dict('records')
            }
        else:
            insights['positive_momentum'] = {'total_count': 0, 'note': 'No high-confidence positive feedback detected'}
        
        # 6. AMBIGUITY & DATA QUALITY METRICS
        ambiguous_data = self.df[
            (self.df['Sentiment_Confidence'] < self.config.CONFIDENCE_THRESHOLD) |
            (self.df['Emotion_Confidence'] < self.config.CONFIDENCE_THRESHOLD)
        ]
        
        insights['data_quality_metrics'] = {
            'total_records': int(len(self.df)),
            'ambiguous_records_count': int(len(ambiguous_data)),
            'ambiguous_percentage': float(len(ambiguous_data) / len(self.df) * 100),
            'avg_feedback_length': float(self.df['Feedback_Length'].mean()),
            'avg_word_count': float(self.df['Word_Count'].mean()),
            'records_requiring_review': int(len(ambiguous_data))
        }
        
        # 7. EMOTION INTENSITY DISTRIBUTION
        insights['emotion_intensity'] = {
            'high_confidence_emotions': int((self.df['Emotion_Confidence'] >= 0.8).sum()),
            'emotion_distribution': self.df['Emotion'].value_counts().head(10).to_dict(),
            'avg_emotion_confidence': float(self.df['Emotion_Confidence'].mean())
        }
        
        # 8. ACTIONABLE RECOMMENDATIONS
        recommendations = []
        
        # Recommendation based on negative topics
        if insights['critical_issues']['total_count'] > 0:
            top_negative_topic = list(insights['critical_issues']['topics_requiring_immediate_attention'].keys())[0] if insights['critical_issues']['topics_requiring_immediate_attention'] else None
            if top_negative_topic:
                recommendations.append({
                    'priority': 'HIGH',
                    'category': 'Issue Resolution',
                    'finding': f"Topic '{top_negative_topic}' has the highest volume of negative feedback",
                    'action': f"Conduct root cause analysis on '{top_negative_topic}' and implement corrective measures within 2 weeks"
                })
        
        # Recommendation based on positive drivers
        if insights['positive_momentum']['total_count'] > 0:
            top_positive_topic = list(insights['positive_momentum']['topics_driving_satisfaction'].keys())[0] if insights['positive_momentum']['topics_driving_satisfaction'] else None
            if top_positive_topic:
                recommendations.append({
                    'priority': 'MEDIUM',
                    'category': 'Strength Amplification',
                    'finding': f"Topic '{top_positive_topic}' is a key satisfaction driver",
                    'action': f"Leverage '{top_positive_topic}' in marketing materials and expand related features"
                })
        
        # Recommendation based on ambiguity
        if insights['data_quality_metrics']['ambiguous_percentage'] > 20:
            recommendations.append({
                'priority': 'MEDIUM',
                'category': 'Data Quality',
                'finding': f"{insights['data_quality_metrics']['ambiguous_percentage']:.1f}% of feedback has low confidence scores",
                'action': "Review feedback collection process and consider adding structured rating scales"
            })
        
        # Recommendation based on emotion patterns
        if 'anger' in insights['emotion_intensity']['emotion_distribution']:
            anger_count = insights['emotion_intensity']['emotion_distribution']['anger']
            if anger_count > len(self.df) * 0.15:
                recommendations.append({
                    'priority': 'HIGH',
                    'category': 'Customer Experience',
                    'finding': f"Significant anger detected in {anger_count} feedback items",
                    'action': "Deploy customer service recovery program and investigate recurring frustration points"
                })
        
        insights['actionable_recommendations'] = recommendations
        
        # 9. SENTIMENT MOMENTUM (if date column exists)
        date_cols = [col for col in self.df.columns if 'date' in col.lower() or 'time' in col.lower()]
        if date_cols:
            try:
                date_col = date_cols[0]
                self.df[date_col] = pd.to_datetime(self.df[date_col], errors='coerce')
                if not self.df[date_col].isna().all():
                    temporal_sentiment = self.df.groupby([pd.Grouper(key=date_col, freq='D'), 'Sentiment']).size().unstack(fill_value=0)
                    insights['temporal_trends'] = {
                        'analysis_period': f"{self.df[date_col].min()} to {self.df[date_col].max()}",
                        'note': 'Temporal sentiment trends available in detailed report'
                    }
            except Exception as e:
                print(f"⚠️ Temporal analysis skipped: {e}")
        
        # 10. EXECUTIVE SUMMARY STATISTICS
        insights['executive_summary_stats'] = {
            'net_sentiment_score': float(
                (insights['sentiment_overview']['sentiment_distribution'].get('POSITIVE', 0) - 
                 insights['sentiment_overview']['sentiment_distribution'].get('NEGATIVE', 0))
            ),
            'top_3_topics': list(insights['topic_deep_dive'].keys())[:3] if insights['topic_deep_dive'] else [],
            'critical_attention_required': insights['critical_issues']['total_count'] > len(self.df) * 0.1,
            'overall_data_quality_score': float(100 - insights['data_quality_metrics']['ambiguous_percentage'])
        }
        
        return self._convert_to_json_serializable(insights)

    def aggregate_results(self) -> Dict[str, Any]:
        """Aggregates and synthesizes analysis results with advanced insights."""
        if self.df.empty:
            raise RuntimeError("Data not ingested.")
        
        print("\n--- Step 8: Aggregation & Synthesis ---")

        if 'Fallback_Reasoning' in self.df.columns:
            reasoning_summary = self.df['Fallback_Reasoning'].value_counts()
            print("\n--- Fallback Reasoning Summary ---")
            print(reasoning_summary.head(10))
            low_confidence_review = self.df[self.df['Fallback_Reasoning'] != 'Confidence High'].head(
                self.config.TOP_N_REPORT
            ).to_dict('records')
            low_confidence_review = [self._convert_to_json_serializable(record) for record in low_confidence_review]
        else:
            print("\n⚠️ Fallback Reasoning was not run.")
            low_confidence_review = []

        # Generate advanced insights
        advanced_insights = self._generate_advanced_insights()

        total_count = len(self.df)
        sentiment_dist = self.df['Sentiment'].value_counts(normalize=True).mul(100).to_dict()
        emotion_dist = self.df['Emotion'].value_counts().head(self.config.TOP_N_REPORT).to_dict()
        topic_dist = self.df['Topic_Name'].value_counts().to_dict()
        sentiment_by_topic = self.df.groupby('Topic_Name')['Sentiment'].value_counts(
            normalize=True
        ).mul(100).unstack(fill_value=0).to_dict('index')

        self.aggregation_metrics = {
            "analysis_metadata": {
                "total_feedback_count": int(total_count),
                "analysis_timestamp": datetime.now().isoformat(),
                "device_used": self.device_type.upper(),
                "model_versions": {
                    "sentiment": self.config.SENTIMENT_MODEL,
                    "emotion": self.config.ZERO_SHOT_MODEL,
                    "reasoning": self.config.LLM_MODEL
                }
            },
            "basic_distributions": {
                "sentiment_distribution_%": self._convert_to_json_serializable(sentiment_dist),
                "top_emotions_count": self._convert_to_json_serializable(emotion_dist),
                "top_topics_count": self._convert_to_json_serializable(
                    dict(list(topic_dist.items())[:self.config.TOP_N_REPORT])
                ),
                "sentiment_by_topic_%": self._convert_to_json_serializable(sentiment_by_topic),
            },
            "advanced_insights": advanced_insights,
            "low_confidence_samples": low_confidence_review,
            "schema_details": [str(col) for col in self.df.columns]
        }
        
        print("✅ Aggregation & Synthesis Complete.")
        return self.aggregation_metrics

    def generate_visual_reports(self, output_path: str = 'reports/visuals.png'):
        """Generates comprehensive visualization reports."""
        if self.df.empty:
            raise RuntimeError("Data not ingested.")
        
        required_cols = ['Sentiment', 'Emotion', 'Topic_Name']
        if not all(col in self.df.columns for col in required_cols):
            print("⚠️ Skipping visualization: Required analysis columns missing.")
            return

        print("\n--- Step 9: Visualization Layer ---")
        
        # Create comprehensive dashboard
        fig = plt.figure(figsize=(20, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # 1. Sentiment Distribution (Pie)
        ax1 = fig.add_subplot(gs[0, 0])
        sentiment_data = self.df['Sentiment'].value_counts().drop(labels=['N/A'], errors='ignore')
        if not sentiment_data.empty:
            colors = {'POSITIVE': '#4CAF50', 'NEGATIVE': '#f44336', 'NEUTRAL': '#FFC107'}
            pie_colors = [colors.get(label, '#9E9E9E') for label in sentiment_data.index]
            ax1.pie(sentiment_data, labels=sentiment_data.index, autopct='%1.1f%%', 
                   startangle=90, colors=pie_colors)
            ax1.set_title('A. Sentiment Distribution', fontweight='bold')
        
        # 2. Top Emotions (Bar)
        ax2 = fig.add_subplot(gs[0, 1])
        emotion_data = self.df['Emotion'].value_counts().drop(labels=['N/A'], errors='ignore').head(8)
        if not emotion_data.empty:
            sns.barplot(x=emotion_data.values, y=emotion_data.index, ax=ax2, palette="viridis")
            ax2.set_title('B. Top Emotions Detected', fontweight='bold')
            ax2.set_xlabel('Count')
        
        # 3. Top Topics (Bar)
        ax3 = fig.add_subplot(gs[0, 2])
        topic_data = self.df['Topic_Name'].value_counts().drop(
            labels=['N/A', 'Outlier/Misc'], errors='ignore'
        ).head(8)
        if not topic_data.empty:
            sns.barplot(x=topic_data.values, y=topic_data.index, ax=ax3, palette="magma")
            ax3.set_title('C. Top Discussion Topics', fontweight='bold')
            ax3.set_xlabel('Count')
        
        # 4. Sentiment by Topic (Stacked Bar)
        ax4 = fig.add_subplot(gs[1, :])
        sentiment_topic = self.df[~self.df['Topic_Name'].isin(['N/A', 'Outlier/Misc'])].groupby(
            ['Topic_Name', 'Sentiment']
        ).size().unstack(fill_value=0)
        
        if not sentiment_topic.empty:
            top_topics = sentiment_topic.sum(axis=1).nlargest(10).index
            sentiment_topic_top = sentiment_topic.loc[top_topics]
            sentiment_topic_top.plot(kind='barh', stacked=True, ax=ax4, 
                                     color=['#f44336', '#FFC107', '#4CAF50'])
            ax4.set_title('D. Sentiment Distribution Across Topics', fontweight='bold')
            ax4.set_xlabel('Count')
            ax4.legend(title='Sentiment', bbox_to_anchor=(1.05, 1))
        
        # 5. Confidence Score Distribution (Histogram)
        ax5 = fig.add_subplot(gs[2, 0])
        self.df['Sentiment_Confidence'].hist(bins=20, ax=ax5, color='skyblue', edgecolor='black')
        ax5.axvline(self.config.CONFIDENCE_THRESHOLD, color='red', linestyle='--', 
                   label=f'Threshold ({self.config.CONFIDENCE_THRESHOLD})')
        ax5.set_title('E. Sentiment Confidence Distribution', fontweight='bold')
        ax5.set_xlabel('Confidence Score')
        ax5.set_ylabel('Frequency')
        ax5.legend()
        
        # 6. Emotion-Sentiment Heatmap
        ax6 = fig.add_subplot(gs[2, 1])
        emotion_sentiment_crosstab = pd.crosstab(
            self.df['Emotion'], 
            self.df['Sentiment'], 
            normalize='index'
        ).mul(100)
        
        if not emotion_sentiment_crosstab.empty:
            sns.heatmap(emotion_sentiment_crosstab, annot=True, fmt='.1f', 
                       cmap='YlOrRd', ax=ax6, cbar_kws={'label': 'Percentage'})
            ax6.set_title('F. Emotion-Sentiment Correlation (%)', fontweight='bold')
            ax6.set_xlabel('Sentiment')
            ax6.set_ylabel('Emotion')
        
        # 7. Word Count vs Sentiment (Box Plot)
        ax7 = fig.add_subplot(gs[2, 2])
        sentiment_order = ['NEGATIVE', 'NEUTRAL', 'POSITIVE']
        valid_sentiments = [s for s in sentiment_order if s in self.df['Sentiment'].unique()]
        
        if valid_sentiments and 'Word_Count' in self.df.columns:
            sns.boxplot(data=self.df, y='Sentiment', x='Word_Count', 
                       order=valid_sentiments, ax=ax7, palette='Set2')
            ax7.set_title('G. Feedback Length by Sentiment', fontweight='bold')
            ax7.set_xlabel('Word Count')
        
        plt.suptitle(f'Enterprise Feedback Analysis Dashboard (Device: {self.device_type.upper()})', 
                    fontsize=18, fontweight='bold', y=0.995)
        
        plt.tight_layout()
        plt.show()
        print(f"✅ Comprehensive Visualization Complete.")

    def generate_insights_and_output(self, output_file: str = 'reports/structured_report.json') -> str:
        """Generates executive insights and exports structured report."""
        if not hasattr(self, 'aggregation_metrics'):
            raise RuntimeError("Metrics not aggregated.")
        
        metrics = self.aggregation_metrics
        print("\n--- Step 10: Executive Insight Generation & Output ---")

        # Build Executive Summary
        advanced = metrics['advanced_insights']
        sentiment_overview = advanced['sentiment_overview']
        critical = advanced['critical_issues']
        positive = advanced['positive_momentum']
        recommendations = advanced['actionable_recommendations']
        
        exec_summary = f"""
{'='*80}
{self.config.INSIGHT_TONE.upper()}
{'='*80}

📊 ANALYSIS OVERVIEW
{'─'*80}
• Total Feedback Analyzed: {metrics['analysis_metadata']['total_feedback_count']:,}
• Analysis Timestamp: {metrics['analysis_metadata']['analysis_timestamp']}
• Processing Device: {metrics['analysis_metadata']['device_used']}
• Net Sentiment Score: {advanced['executive_summary_stats']['net_sentiment_score']:.1f}%
• Data Quality Score: {advanced['executive_summary_stats']['overall_data_quality_score']:.1f}%

🎯 KEY FINDINGS
{'─'*80}
1. SENTIMENT LANDSCAPE
   • Dominant Sentiment: {sentiment_overview['dominant_sentiment']} ({sentiment_overview['sentiment_distribution'].get(sentiment_overview['dominant_sentiment'], 0):.1f}%)
   • High-Confidence Classifications: {sentiment_overview['high_confidence_percentage']:.1f}%
   • Average Confidence: {sentiment_overview['average_confidence']:.2f}

2. CRITICAL ISSUES REQUIRING ATTENTION
   • High-Priority Negative Feedback: {critical['total_count']} items ({critical.get('percentage_of_total', 0):.1f}%)
"""
        
        if critical['total_count'] > 0:
            exec_summary += f"   • Top Issue Topics:\n"
            for topic, count in list(critical.get('topics_requiring_immediate_attention', {}).items())[:3]:
                exec_summary += f"     - {topic}: {count} mentions\n"
        
        exec_summary += f"""
3. POSITIVE MOMENTUM AREAS
   • Strong Positive Feedback: {positive['total_count']} items ({positive.get('percentage_of_total', 0):.1f}%)
"""
        
        if positive['total_count'] > 0:
            exec_summary += f"   • Success Drivers:\n"
            for topic, count in list(positive.get('topics_driving_satisfaction', {}).items())[:3]:
                exec_summary += f"     - {topic}: {count} mentions\n"
        
        exec_summary += f"""
4. TOPIC ANALYSIS INSIGHTS
   • Primary Discussion Areas: {', '.join(advanced['executive_summary_stats']['top_3_topics'][:3])}
   • Total Unique Topics Identified: {len(advanced['topic_deep_dive'])}
"""
        
        # Add top 3 topic details
        for i, (topic, data) in enumerate(list(advanced['topic_deep_dive'].items())[:3], 1):
            exec_summary += f"""
   Topic {i}: {topic}
     - Volume: {data['volume']} ({data['percentage_of_total']:.1f}%)
     - Negative Rate: {data['negative_percentage']:.1f}%
     - Dominant Emotion: {data['dominant_emotion']}
"""
        
        exec_summary += f"""
🚨 ACTIONABLE RECOMMENDATIONS
{'─'*80}
"""
        
        for i, rec in enumerate(recommendations, 1):
            exec_summary += f"""
{i}. [{rec['priority']}] {rec['category']}
   Finding: {rec['finding']}
   Action: {rec['action']}
"""
        
        exec_summary += f"""
📈 DATA QUALITY & CONFIDENCE
{'─'*80}
• Records Requiring Human Review: {advanced['data_quality_metrics']['ambiguous_records_count']} ({advanced['data_quality_metrics']['ambiguous_percentage']:.1f}%)
• Average Feedback Length: {advanced['data_quality_metrics']['avg_word_count']:.1f} words
• Emotion Detection Confidence: {advanced['emotion_intensity']['avg_emotion_confidence']:.2f}

{'='*80}
END OF EXECUTIVE SUMMARY
{'='*80}
"""
        
        # Save detailed JSON report
        output_dir = os.path.dirname(output_file)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        with open(output_file, 'w') as f:
            json.dump(metrics, f, indent=4)
        
        print(f"✅ Detailed Report exported to: {output_file}")
        
        # Also save executive summary as text
        summary_file = output_file.replace('.json', '_executive_summary.txt')
        with open(summary_file, 'w') as f:
            f.write(exec_summary)
        print(f"✅ Executive Summary exported to: {summary_file}")
        
        return exec_summary

    def export_enriched_data(self, output_format: str = 'excel') -> str:
        """
        Exports the complete enriched dataset with all analysis columns.
        Leadership can use this for user-wise reporting and deeper analysis.
        
        Args:
            output_format: 'excel', 'csv', or 'both'
        
        Returns:
            Path to exported file(s)
        """
        if self.df.empty:
            raise RuntimeError("No data to export. Run analysis first.")
        
        print("\n" + "="*80)
        print("EXPORTING ENRICHED DATASET FOR LEADERSHIP REVIEW")
        print("="*80)
        
        # Create reports directory if it doesn't exist
        os.makedirs('reports', exist_ok=True)
        
        # Prepare export dataframe with user-friendly column names
        export_df = self.df.copy()
        
        # Reorder columns for better readability
        priority_columns = [
            'Original_Feedback',
            'Sentiment',
            'Sentiment_Confidence',
            'Emotion',
            'Emotion_Confidence',
            'Topic_Name',
            'Topic_ID',
            'Fallback_Reasoning',
            'Cleaned_Feedback',
            'Feedback_Length',
            'Word_Count'
        ]
        
        # Get remaining columns not in priority list
        remaining_cols = [col for col in export_df.columns if col not in priority_columns]
        
        # Combine with priority columns first
        ordered_columns = [col for col in priority_columns if col in export_df.columns] + remaining_cols
        export_df = export_df[ordered_columns]
        
        # Rename columns for better readability
        column_rename_map = {
            'Original_Feedback': 'Feedback_Text',
            'Sentiment': 'Sentiment_Label',
            'Sentiment_Confidence': 'Sentiment_Confidence_Score',
            'Emotion': 'Primary_Emotion',
            'Emotion_Confidence': 'Emotion_Confidence_Score',
            'Topic_Name': 'Discussion_Topic',
            'Topic_ID': 'Topic_Cluster_ID',
            'Fallback_Reasoning': 'AI_Analysis_Notes',
            'Cleaned_Feedback': 'Preprocessed_Text',
            'Feedback_Length': 'Character_Count',
            'Word_Count': 'Word_Count'
        }
        
        export_df = export_df.rename(columns=column_rename_map)
        
        # Add analysis metadata columns
        export_df.insert(0, 'Analysis_Date', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
        export_df.insert(1, 'Record_ID', range(1, len(export_df) + 1))
        
        # Add priority flag for leadership attention
        export_df['Requires_Leadership_Review'] = export_df.apply(
            lambda row: 'YES - Critical' if (
                row.get('Sentiment_Label') == 'NEGATIVE' and 
                row.get('Sentiment_Confidence_Score', 0) >= 0.75
            ) else (
                'YES - Low Confidence' if (
                    row.get('Sentiment_Confidence_Score', 1) < self.config.CONFIDENCE_THRESHOLD or
                    row.get('Emotion_Confidence_Score', 1) < self.config.CONFIDENCE_THRESHOLD
                ) else 'No'
            ),
            axis=1
        )
        
        # Add sentiment category for easier filtering
        export_df['Sentiment_Category'] = export_df['Sentiment_Label'].map({
            'POSITIVE': '🟢 Positive',
            'NEGATIVE': '🔴 Negative',
            'NEUTRAL': '🟡 Neutral'
        }).fillna(export_df['Sentiment_Label'])
        
        exported_files = []
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Export to Excel with formatting
        if output_format in ['excel', 'both']:
            excel_path = f'reports/enriched_feedback_data_{timestamp}.xlsx'
            
            try:
                with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
                    # Main data sheet
                    export_df.to_excel(writer, sheet_name='Complete_Analysis', index=False)
                    
                    # Summary statistics sheet
                    summary_stats = pd.DataFrame({
                        'Metric': [
                            'Total Feedback Count',
                            'Positive Feedback',
                            'Negative Feedback',
                            'Neutral Feedback',
                            'High Confidence Records',
                            'Requires Review',
                            'Unique Topics',
                            'Unique Emotions',
                            'Average Word Count',
                            'Analysis Device'
                        ],
                        'Value': [
                            len(export_df),
                            (export_df['Sentiment_Label'] == 'POSITIVE').sum(),
                            (export_df['Sentiment_Label'] == 'NEGATIVE').sum(),
                            (export_df['Sentiment_Label'] == 'NEUTRAL').sum(),
                            (export_df['Sentiment_Confidence_Score'] >= 0.8).sum(),
                            (export_df['Requires_Leadership_Review'].str.startswith('YES')).sum(),
                            export_df['Discussion_Topic'].nunique(),
                            export_df['Primary_Emotion'].nunique(),
                            f"{export_df['Word_Count'].mean():.1f}",
                            self.device_type.upper()
                        ]
                    })
                    summary_stats.to_excel(writer, sheet_name='Summary_Stats', index=False)
                    
                    # Critical items sheet
                    critical_items = export_df[
                        export_df['Requires_Leadership_Review'] == 'YES - Critical'
                    ].copy()
                    if not critical_items.empty:
                        critical_items.to_excel(writer, sheet_name='Critical_Items', index=False)
                    
                    # Topic breakdown sheet
                    topic_breakdown = export_df.groupby('Discussion_Topic').agg({
                        'Record_ID': 'count',
                        'Sentiment_Label': lambda x: x.value_counts().to_dict(),
                        'Sentiment_Confidence_Score': 'mean',
                        'Word_Count': 'mean'
                    }).round(2)
                    topic_breakdown.columns = ['Count', 'Sentiment_Distribution', 'Avg_Confidence', 'Avg_Words']
                    topic_breakdown = topic_breakdown.sort_values('Count', ascending=False)
                    topic_breakdown.to_excel(writer, sheet_name='Topic_Breakdown')
                    
                    # User-wise analysis (if user column exists)
                    user_cols = [col for col in export_df.columns if 'user' in col.lower() or 'customer' in col.lower() or 'id' in col.lower()]
                    if user_cols:
                        user_col = user_cols[0]
                        user_analysis = export_df.groupby(user_col).agg({
                            'Record_ID': 'count',
                            'Sentiment_Label': lambda x: x.mode()[0] if not x.mode().empty else 'N/A',
                            'Sentiment_Confidence_Score': 'mean',
                            'Primary_Emotion': lambda x: x.mode()[0] if not x.mode().empty else 'N/A'
                        }).round(2)
                        user_analysis.columns = ['Feedback_Count', 'Dominant_Sentiment', 'Avg_Confidence', 'Dominant_Emotion']
                        user_analysis = user_analysis.sort_values('Feedback_Count', ascending=False)
                        user_analysis.to_excel(writer, sheet_name='User_Analysis')
                
                exported_files.append(excel_path)
                print(f"✅ Excel file exported: {excel_path}")
                print(f"   📊 Sheets included:")
                print(f"      - Complete_Analysis: Full enriched dataset")
                print(f"      - Summary_Stats: Key metrics overview")
                print(f"      - Critical_Items: High-priority items")
                print(f"      - Topic_Breakdown: Topic-level insights")
                if user_cols:
                    print(f"      - User_Analysis: User-wise aggregation")
                    
            except Exception as e:
                print(f"⚠️ Excel export failed: {e}")
        
        # Export to CSV
        if output_format in ['csv', 'both']:
            csv_path = f'reports/enriched_feedback_data_{timestamp}.csv'
            
            try:
                export_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
                exported_files.append(csv_path)
                print(f"✅ CSV file exported: {csv_path}")
            except Exception as e:
                print(f"⚠️ CSV export failed: {e}")
        
        # Create data dictionary for reference
        data_dict_path = f'reports/data_dictionary_{timestamp}.txt'
        try:
            with open(data_dict_path, 'w') as f:
                f.write("="*80 + "\n")
                f.write("ENRICHED DATASET - DATA DICTIONARY\n")
                f.write("="*80 + "\n\n")
                f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Total Records: {len(export_df)}\n")
                f.write(f"Total Columns: {len(export_df.columns)}\n\n")
                
                f.write("COLUMN DESCRIPTIONS:\n")
                f.write("-"*80 + "\n\n")
                
                column_descriptions = {
                    'Analysis_Date': 'Timestamp when the analysis was performed',
                    'Record_ID': 'Sequential record identifier',
                    'Feedback_Text': 'Original feedback/review text from user',
                    'Sentiment_Label': 'Classified sentiment (POSITIVE/NEGATIVE/NEUTRAL)',
                    'Sentiment_Confidence_Score': 'AI confidence in sentiment classification (0-1 scale)',
                    'Primary_Emotion': 'Dominant emotion detected (joy, anger, sadness, etc.)',
                    'Emotion_Confidence_Score': 'AI confidence in emotion classification (0-1 scale)',
                    'Discussion_Topic': 'Main topic/theme identified in the feedback',
                    'Topic_Cluster_ID': 'Numerical cluster ID for the topic',
                    'AI_Analysis_Notes': 'Additional AI-generated insights for ambiguous cases',
                    'Preprocessed_Text': 'Cleaned version of feedback (for technical reference)',
                    'Character_Count': 'Total characters in original feedback',
                    'Word_Count': 'Total words in original feedback',
                    'Requires_Leadership_Review': 'Flag indicating if manual review is recommended',
                    'Sentiment_Category': 'User-friendly sentiment label with visual indicator'
                }
                
                for col in export_df.columns:
                    desc = column_descriptions.get(col, 'Original column from source data')
                    f.write(f"{col}:\n")
                    f.write(f"  {desc}\n")
                    f.write(f"  Data Type: {export_df[col].dtype}\n")
                    f.write(f"  Non-Null Count: {export_df[col].notna().sum()}/{len(export_df)}\n")
                    if export_df[col].dtype == 'object':
                        unique_count = export_df[col].nunique()
                        f.write(f"  Unique Values: {unique_count}\n")
                        if unique_count <= 10:
                            f.write(f"  Values: {', '.join(map(str, export_df[col].unique()[:10]))}\n")
                    f.write("\n")
                
                f.write("\n" + "="*80 + "\n")
                f.write("USAGE RECOMMENDATIONS FOR LEADERSHIP:\n")
                f.write("="*80 + "\n\n")
                f.write("1. EXCEL PIVOT TABLES:\n")
                f.write("   - Create pivot by 'Discussion_Topic' vs 'Sentiment_Label'\n")
                f.write("   - Analyze 'Requires_Leadership_Review' = YES items\n")
                f.write("   - Filter by confidence scores < 0.7 for quality review\n\n")
                
                f.write("2. GOOGLE SHEETS ANALYSIS:\n")
                f.write("   - Use FILTER() to isolate critical negative feedback\n")
                f.write("   - Create charts from 'Sentiment_Category' column\n")
                f.write("   - Apply conditional formatting on confidence scores\n\n")
                
                f.write("3. USER-WISE REPORTING:\n")
                f.write("   - Sort by user ID columns to track individual patterns\n")
                f.write("   - Identify power users vs detractors\n")
                f.write("   - Monitor sentiment trends per user over time\n\n")
                
                f.write("4. ACTIONABLE INSIGHTS:\n")
                f.write("   - Focus on 'YES - Critical' items first\n")
                f.write("   - Group by 'Discussion_Topic' for thematic analysis\n")
                f.write("   - Track 'Primary_Emotion' patterns for UX improvements\n\n")
            
            exported_files.append(data_dict_path)
            print(f"✅ Data Dictionary exported: {data_dict_path}")
            
        except Exception as e:
            print(f"⚠️ Data Dictionary export failed: {e}")
        
        # Download files in Colab
        if COLAB_ENV and exported_files:
            print("\n" + "="*80)
            print("📥 DOWNLOADING FILES (Colab Environment)")
            print("="*80)
            try:
                for file_path in exported_files:
                    if os.path.exists(file_path):
                        files.download(file_path)
                        print(f"✅ Downloaded: {file_path}")
            except Exception as e:
                print(f"⚠️ Auto-download failed: {e}")
                print("Files are saved in the 'reports' folder. Please download manually.")
        
        print("\n" + "="*80)
        print("EXPORT SUMMARY")
        print("="*80)
        print(f"Total Records Exported: {len(export_df):,}")
        print(f"Total Columns: {len(export_df.columns)}")
        print(f"Critical Items: {(export_df['Requires_Leadership_Review'] == 'YES - Critical').sum()}")
        print(f"Items Requiring Review: {(export_df['Requires_Leadership_Review'].str.startswith('YES')).sum()}")
        print(f"\nExported Files:")
        for file_path in exported_files:
            print(f"  • {file_path}")
        print("="*80)
        
        return exported_files

    def generate_user_wise_report(self, user_column: str = None) -> pd.DataFrame:
        """
        Generates a comprehensive user-wise aggregated report.
        
        Args:
            user_column: Name of the column containing user identifiers.
                        If None, will auto-detect.
        
        Returns:
            DataFrame with user-level aggregations
        """
        if self.df.empty:
            raise RuntimeError("No data available. Run analysis first.")
        
        print("\n" + "="*80)
        print("GENERATING USER-WISE AGGREGATED REPORT")
        print("="*80)
        
        # Auto-detect user column if not provided
        if user_column is None:
            user_candidates = [col for col in self.df.columns 
                             if any(keyword in col.lower() 
                                  for keyword in ['user', 'customer', 'client', 'account'])]
            
            if not user_candidates:
                print("⚠️ No user identifier column found. Using index as user ID.")
                self.df['Auto_User_ID'] = self.df.index
                user_column = 'Auto_User_ID'
            else:
                user_column = user_candidates[0]
                print(f"✅ Auto-detected user column: {user_column}")
        
        # Create user-wise aggregations
        user_report = self.df.groupby(user_column).agg({
            'Original_Feedback': 'count',  # Total feedback count
            'Sentiment': [
                lambda x: (x == 'POSITIVE').sum(),
                lambda x: (x == 'NEGATIVE').sum(),
                lambda x: (x == 'NEUTRAL').sum(),
                lambda x: x.mode()[0] if not x.mode().empty else 'N/A'
            ],
            'Sentiment_Confidence': 'mean',
            'Emotion': lambda x: x.mode()[0] if not x.mode().empty else 'N/A',
            'Topic_Name': lambda x: ', '.join(x.value_counts().head(3).index.tolist()),
            'Word_Count': 'mean'
        }).round(2)
        
        # Flatten column names
        user_report.columns = [
            'Total_Feedback_Count',
            'Positive_Count',
            'Negative_Count',
            'Neutral_Count',
            'Dominant_Sentiment',
            'Avg_Sentiment_Confidence',
            'Dominant_Emotion',
            'Top_Topics_Discussed',
            'Avg_Words_Per_Feedback'
        ]
        
        # Calculate sentiment ratio
        user_report['Positive_Ratio_%'] = (
            user_report['Positive_Count'] / user_report['Total_Feedback_Count'] * 100
        ).round(1)
        
        user_report['Negative_Ratio_%'] = (
            user_report['Negative_Count'] / user_report['Total_Feedback_Count'] * 100
        ).round(1)
        
        # Add user engagement score (combination of volume and positivity)
        user_report['Engagement_Score'] = (
            (user_report['Total_Feedback_Count'] * 0.3) +
            (user_report['Positive_Ratio_%'] * 0.5) +
            (user_report['Avg_Sentiment_Confidence'] * 100 * 0.2)
        ).round(1)
        
        # Categorize users
        def categorize_user(row):
            if row['Negative_Ratio_%'] > 60:
                return '🔴 Detractor'
            elif row['Positive_Ratio_%'] > 60:
                return '🟢 Promoter'
            elif row['Total_Feedback_Count'] >= user_report['Total_Feedback_Count'].quantile(0.75):
                return '🔵 Power User'
            else:
                return '🟡 Neutral'
        
        user_report['User_Category'] = user_report.apply(categorize_user, axis=1)
        
        # Sort by engagement score
        user_report = user_report.sort_values('Engagement_Score', ascending=False)
        
        # Export user report
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        user_report_path = f'reports/user_wise_report_{timestamp}.xlsx'
        
        try:
            with pd.ExcelWriter(user_report_path, engine='openpyxl') as writer:
                user_report.to_excel(writer, sheet_name='User_Analysis')
                
                # Add summary by user category
                category_summary = user_report.groupby('User_Category').agg({
                    'Total_Feedback_Count': ['count', 'sum'],
                    'Positive_Ratio_%': 'mean',
                    'Negative_Ratio_%': 'mean',
                    'Engagement_Score': 'mean'
                }).round(2)
                category_summary.to_excel(writer, sheet_name='Category_Summary')
            
            print(f"✅ User-wise report exported: {user_report_path}")
            
            # Download in Colab
            if COLAB_ENV:
                try:
                    files.download(user_report_path)
                except:
                    pass
                    
        except Exception as e:
            print(f"⚠️ Export failed: {e}")
        
        print("\nUSER REPORT SUMMARY:")
        print(f"  Total Unique Users: {len(user_report)}")
        print(f"  Promoters: {(user_report['User_Category'] == '🟢 Promoter').sum()}")
        print(f"  Detractors: {(user_report['User_Category'] == '🔴 Detractor').sum()}")
        print(f"  Power Users: {(user_report['User_Category'] == '🔵 Power User').sum()}")
        print(f"  Neutral: {(user_report['User_Category'] == '🟡 Neutral').sum()}")
        
        return user_report

    def run_full_analysis(self, file_content: Union[str, StringIO, BytesIO], file_name: str, **kwargs) -> Dict[str, Any]:
        """Runs the entire pipeline with interactive configuration."""
        print(f"\n{'='*80}")
        print(f"STARTING ENTERPRISE FEEDBACK ANALYSIS: {file_name}")
        print(f"{'='*80}")

        file_extension = os.path.splitext(file_name)[1].lower()
        source_type = 'csv' if file_extension in ['.csv', '.txt'] else 'excel'

        initial_guess_col = self.ingest_data(source=file_content, source_type=source_type, **kwargs)
        selected_feedback_col = interactive_column_selection(self.df, initial_guess_col)
        analysis_map = interactive_analysis_selection()

        self.df = self.df.rename(columns={selected_feedback_col: 'Original_Feedback'})

        self.preprocess_data()

        if analysis_map["Sentiment Analysis"]:
            self.analyze_sentiment()
        else:
            self.df['Sentiment'] = 'N/A'
            self.df['Sentiment_Confidence'] = 0.0

        if analysis_map["Emotion Detection"]:
            self.analyze_emotion()
        else:
            self.df['Emotion'] = 'N/A'
            self.df['Emotion_Confidence'] = 0.0

        if analysis_map["Topic Modeling"]:
            self.analyze_topics()
        else:
            self.df['Topic_ID'] = -1
            self.df['Topic_Name'] = 'N/A'

        if analysis_map["Fallback Reasoning"]:
            if analysis_map["Sentiment Analysis"] and analysis_map["Emotion Detection"]:
                self.apply_fallback_reasoning()
            else:
                print("⚠️ Skipping Fallback Reasoning: Sentiment and Emotion analysis must be enabled.")
                self.df['Fallback_Reasoning'] = 'Skipped: Dependencies not met'
        else:
            self.df['Fallback_Reasoning'] = 'Not Run'

        self.aggregate_results()
        self.generate_visual_reports()
        executive_summary = self.generate_insights_and_output(
            output_file=f"reports/{file_name}_analysis.json"
        )

        # Export enriched data for leadership
        print("\n" + "="*80)
        print("PREPARING ENRICHED DATA EXPORT FOR LEADERSHIP")
        print("="*80)
        
        export_choice = input("\nWould you like to export the enriched dataset? [y/n]: ").strip().lower()
        
        if export_choice in ['y', 'yes']:
            format_choice = input("Select format (1=Excel, 2=CSV, 3=Both): ").strip()
            
            format_map = {
                '1': 'excel',
                '2': 'csv',
                '3': 'both'
            }
            
            export_format = format_map.get(format_choice, 'excel')
            exported_files = self.export_enriched_data(output_format=export_format)
            
            # Generate user-wise report if user data exists
            user_report_choice = input("\nGenerate user-wise aggregated report? [y/n]: ").strip().lower()
            if user_report_choice in ['y', 'yes']:
                user_report = self.generate_user_wise_report()
                print("\n✅ User-wise report generated successfully!")
        else:
            print("⏭️ Skipping data export.")
            exported_files = []

        # Final GPU memory report
        if self.device_type == "cuda":
            print(f"\n📊 Final GPU Memory Usage: {torch.cuda.memory_allocated(0) / 1e9:.2f} GB")
            torch.cuda.empty_cache()

        return {
            "Executive_Summary": executive_summary,
            "Detailed_Metrics": self.aggregation_metrics,
            "Processed_DataFrame": self.df,
            "Exported_Files": exported_files if 'exported_files' in locals() else []
        }

# ----------------- 4. File Upload and Final Execution -----------------

def main():
    """Main execution function."""
    file_source = None
    file_name = None
    pandas_kwargs = {}

    if COLAB_ENV:
        print("\n" + "="*80)
        print("FILE UPLOAD")
        print("="*80)
        print("Please select your feedback file (CSV, XLSX, XLS, TXT):")
        uploaded = files.upload()

        if uploaded:
            file_name = next(iter(uploaded))
            file_content_bytes = uploaded[file_name]
            file_extension = os.path.splitext(file_name)[1].lower()

            if file_extension in ['.xlsx', '.xls']:
                file_source = BytesIO(file_content_bytes)
                pandas_kwargs['sheet_name'] = 0
                print("✅ Detected EXCEL file.")
            elif file_extension in ['.csv', '.txt']:
                try:
                    file_content_string = file_content_bytes.decode('utf-8')
                except UnicodeDecodeError:
                    file_content_string = file_content_bytes.decode('latin-1')
                file_source = StringIO(file_content_string)
                print("✅ Detected CSV/TXT file.")
            else:
                print(f"❌ Unsupported file type: {file_extension}")
                return
    else:
        print("\n" + "="*80)
        print("DEMO MODE: Using Mock Data")
        print("="*80)
        file_name = "mock_enterprise_feedback.csv"
        mock_csv_data = """id,user_id,date,Review_Text,rating
1,A101,2023-01-01,"The app is slow and the new feature is confusing. Very disappointed.",2
2,A102,2023-01-02,"I love the new design! It's super intuitive and fast. Best update!",5
3,A103,2023-01-03,"The login keeps failing randomly. This is highly frustrating.",1
4,A104,2023-01-04,"Great update makes my tasks much easier. Price is still too high though!",4
5,A105,2023-01-05,"Everything is just fine no strong feelings either way.",3
6,A106,2023-01-06,"Amazing experience! The customer service was excellent and helpful.",5
7,A107,2023-01-07,"Terrible performance on older devices. Needs serious optimization work.",1
8,A108,2023-01-08,"The new features are helpful but the UI is cluttered and confusing.",3
9,A109,2023-01-09,"App crashes frequently when uploading large files. Major issue!",1
10,A110,2023-01-10,"Solid product overall with minor bugs here and there.",4
11,A111,2023-01-11,"The search functionality is broken. Can't find anything anymore.",2
12,A112,2023-01-12,"Brilliant! This solved all my workflow problems. Thank you!",5
13,A113,2023-01-13,"Not sure how I feel about the changes. Need more time to adapt.",3
14,A114,2023-01-14,"Customer support ignored my tickets for weeks. Unacceptable!",1
15,A115,2023-01-15,"Interface improvements are nice but where are the promised features?",3
"""
        file_source = StringIO(mock_csv_data)

    if file_source and file_name:
        try:
            config = AnalysisConfig()
            analyzer = FeedbackAnalyzer(config=config)

            final_report = analyzer.run_full_analysis(
                file_content=file_source,
                file_name=file_name,
                **pandas_kwargs
            )

            print(final_report["Executive_Summary"])
            
            print("\n" + "="*80)
            print("SAMPLE PROCESSED DATA (First 10 rows)")
            print("="*80)
            display_cols = ['Original_Feedback', 'Sentiment', 'Sentiment_Confidence', 'Emotion', 'Topic_Name']
            available_cols = [col for col in display_cols if col in final_report["Processed_DataFrame"].columns]
            print(final_report["Processed_DataFrame"][available_cols].head(10))

        except Exception as e:
            print(f"\n❌ CRITICAL ERROR: {e}")
            import traceback
            traceback.print_exc()
    else:
        print("❌ Execution failed: No valid file source was prepared.")

# Run the main function
if __name__ == "__main__":
    main()