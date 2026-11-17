# Dataset Catalog

Comprehensive inventory of all datasets discovered in the original `Artificial_Cognitive_Intelligence` repository.

## Overview

| Dataset | Source | Format | Records | Modalities | License | Status |
|---------|--------|--------|---------|------------|---------|--------|
| GOEMOTIONS | Google Research | CSV | ~192,000 | Text | Apache-2.0 | ✅ Downloaded |
| BIG5 | Open Psychometrics | CSV | ~1,000,000 | Text | CC0 | ✅ Downloaded |
| 16PF | Open Psychometrics | CSV | ~500,000 | Text | CC0 | ✅ Downloaded |
| KevSun/bigfivepersonalities | Hugging Face | JSON | ~5,000 | Text | MIT | ✅ Downloaded |
| Fatima0923/Automated-Personality-Prediction | Hugging Face | CSV | ~15,000 | Text | CC-BY-4.0 | ✅ Downloaded |
| pracooljain/go_emotions | Hugging Face | Parquet | ~58,000 | Text | Apache-2.0 | ✅ Downloaded |
| openai/gsm8k | Hugging Face | JSONL | 8,792 | Text | MIT | ✅ Downloaded |
| allenai/ai2_arc (ARC-Easy) | Hugging Face | JSONL | 2,251 | Text | Apache-2.0 | ✅ Downloaded |
| hf_alpaca | Hugging Face | JSONL | ~52,000 | Text | CC-BY-NC-4.0 | ✅ Downloaded |
| hf_dolly | Hugging Face | JSONL | ~15,000 | Text | CC-BY-SA-3.0 | ✅ Downloaded |
| hf_ultrachat | Hugging Face | JSONL | ~1,500,000 | Text | Apache-2.0 | ✅ Downloaded |
| hf_oasst1 | Hugging Face | JSONL | ~60,000 | Text | Apache-2.0 | ✅ Downloaded |
| hf_codealpaca | Hugging Face | JSONL | ~20,000 | Text | Apache-2.0 | ✅ Downloaded |
| hf_evol_instruct | Hugging Face | JSONL | ~70,000 | Text | Apache-2.0 | ✅ Downloaded |
| hf_wizardlm | Hugging Face | JSONL | ~196,000 | Text | Apache-2.0 | ✅ Downloaded |
| hf_platypus | Hugging Face | JSONL | ~25,000 | Text | Apache-2.0 | ✅ Downloaded |
| hf_narrativeqa | Hugging Face | JSONL | ~1,500 | Text | Apache-2.0 | ✅ Downloaded |
| hf_openassistant | Hugging Face | JSONL | ~10,000 | Text | Apache-2.0 | ✅ Downloaded |

**Total Records**: ~3,700,000+ (unified: 226,601)

---

## Detailed Dataset Descriptions

### 1. GOEMOTIONS
- **Original Source**: Google Research (Demszky et al., 2020)
- **Location**: `datasets/01_GOEMOTIONS/goemotions_{1,2,3}.csv`
- **Format**: CSV (3 files)
- **Records**: ~192,000 total (64k each)
- **Columns**: `text`, `id`, `author`, `subreddit`, `link_id`, `parent_id`, `created_utc`, `rater_id`, `example_very_unclear`, 27 emotion labels (admiration, amusement, anger, annoyance, approval, caring, confusion, curiosity, desire, disappointment, disapproval, disgust, embarrassment, excitement, fear, gratitude, grief, joy, love, nervousness, optimism, pride, realization, relief, remorse, sadness, surprise, neutral)
- **Modalities**: Text only
- **Task**: Multi-label emotion classification
- **License**: Apache-2.0
- **Quality Issues**: 
  - Some records have `example_very_unclear=True`
  - Class imbalance (neutral dominant)
  - Reddit-specific language
- **Recommended Preprocessing**: Filter unclear examples, balance classes, remove metadata columns

### 2. BIG5 (Open Psychometrics)
- **Original Source**: Open Psychometrics (IPIP-NEO)
- **Location**: `datasets/02_PSYCHOMETRICS/BIG5/extracted/BIG5/data.csv`
- **Format**: CSV
- **Records**: ~1,000,000
- **Columns**: 120+ items (B5_1 through B5_120) + demographics (age, gender, education, etc.)
- **Modalities**: Text (survey responses) + Structured (demographics)
- **Task**: Personality assessment / Big Five trait prediction
- **License**: CC0 (Public Domain)
- **Quality Issues**: 
  - Raw Likert scale responses (1-5)
  - Missing demographic data
  - No text content for language modeling
- **Recommended Preprocessing**: Compute traits, create text descriptions, filter incomplete

### 3. 16PF (Open Psychometrics)
- **Original Source**: Open Psychometrics (16 Personality Factors)
- **Location**: `datasets/02_PSYCHOMETRICS/16PF/extracted/16PF/data.csv`
- **Format**: CSV
- **Records**: ~500,000
- **Columns**: 160+ items + demographics
- **Modalities**: Text (survey responses) + Structured
- **Task**: Personality assessment / 16PF trait prediction
- **License**: CC0 (Public Domain)
- **Quality Issues**: Similar to BIG5
- **Recommended Preprocessing**: Score factors, create text descriptions

### 4. KevSun/bigfivepersonalities
- **Original Source**: Hugging Face (KevSun)
- **Location**: `datasets/04_HUGGINGFACE/KevSun__bigfivepersonalities/output_data3b.json`
- **Format**: JSON
- **Records**: ~5,000
- **Columns**: `text`, `personality_traits` (O, C, E, A, N scores)
- **Modalities**: Text
- **Task**: Personality trait prediction from text
- **License**: MIT
- **Quality Issues**: Small dataset, synthetic text
- **Recommended Preprocessing**: Use for personality-conditioned generation

### 5. Fatima0923/Automated-Personality-Prediction
- **Original Source**: Hugging Face (Fatima0923) - Reddit personality dataset
- **Location**: `datasets/04_HUGGINGFACE/Fatima0923__Automated-Personality-Prediction/Personality Datasets - Reddit/{train,eval,val}_set.csv`
- **Format**: CSV (3 splits)
- **Records**: ~15,000 total
- **Columns**: `text`, `label` (personality type), `split`
- **Modalities**: Text
- **Task**: Personality type classification (MBTI-style)
- **License**: CC-BY-4.0
- **Quality Issues**: 
  - Class imbalance
  - Reddit-specific language
  - Self-reported labels
- **Recommended Preprocessing**: Balance classes, clean Reddit formatting

### 6. pracooljain/go_emotions
- **Original Source**: Hugging Face (pracooljain) - GoEmotions in Parquet
- **Location**: `datasets/04_HUGGINGFACE/pracooljain__go_emotions/{raw,simplified}/{train,test,validation}.parquet`
- **Format**: Parquet (4 files)
- **Records**: ~58,000 total
- **Columns**: `text`, `labels` (27 emotions), `id`
- **Modalities**: Text
- **Task**: Multi-label emotion classification
- **License**: Apache-2.0
- **Quality Issues**: Duplicate of GOEMOTIONS with different format
- **Recommended Preprocessing**: Deduplicate against CSV version

### 7. openai/gsm8k
- **Original Source**: OpenAI (Cobbe et al., 2021)
- **Location**: `datasets/04_HUGGINGFACE/openai__gsm8k/{train,test}.jsonl`
- **Format**: JSONL (2 splits)
- **Records**: 7,473 train + 1,319 test
- **Columns**: `question` (word problem), `answer` (step-by-step solution with `####` final answer)
- **Modalities**: Text
- **Task**: Mathematical reasoning
- **License**: MIT
- **Quality Issues**: High quality, but math-specific
- **Recommended Preprocessing**: Extract reasoning traces, format as instruction/response

### 8. allenai/ai2_arc (ARC-Easy)
- **Original Source**: Allen Institute for AI (Clark et al., 2018)
- **Location**: `datasets/04_HUGGINGFACE/allenai__ai2_arc/train.jsonl`
- **Format**: JSONL
- **Records**: 2,251
- **Columns**: `id`, `question`, `choices` (label/text), `answerKey`
- **Modalities**: Text
- **Task**: Multiple-choice science reasoning
- **License**: Apache-2.0
- **Quality Issues**: Small dataset, multiple choice format
- **Recommended Preprocessing**: Format as QA with options

### 9. hf_alpaca (tatsu-lab/alpaca)
- **Original Source**: Stanford Alpaca (Taori et al., 2023)
- **Location**: `datasets/hf_alpaca.jsonl`
- **Format**: JSONL
- **Records**: ~52,000
- **Columns**: `instruction`, `input`, `output`, `text` (formatted prompt)
- **Modalities**: Text
- **Task**: Instruction following
- **License**: CC-BY-NC-4.0 (Non-commercial!)
- **Quality Issues**: Non-commercial license, some low-quality outputs
- **Recommended Preprocessing**: Filter by quality, remove NC license if commercial use

### 10. hf_dolly (databricks/databricks-dolly-15k)
- **Original Source**: Databricks (Conover et al., 2023)
- **Location**: `datasets/hf_dolly.jsonl`
- **Format**: JSONL
- **Records**: ~15,000
- **Columns**: `instruction`, `context`, `response`, `category`
- **Modalities**: Text
- **Task**: Instruction following
- **License**: CC-BY-SA-3.0 (ShareAlike!)
- **Quality Issues**: ShareAlike license, human-written but variable quality
- **Recommended Preprocessing**: License compliance check

### 11. hf_ultrachat (stingning/ultrachat)
- **Original Source**: UltraChat (Ding et al., 2023)
- **Location**: `datasets/hf_ultrachat.jsonl`
- **Format**: JSONL
- **Records**: ~1,500,000 (sampled)
- **Columns**: `data` (list of conversation turns), `id`
- **Modalities**: Text (multi-turn conversations)
- **Task**: Conversation / Chat
- **License**: Apache-2.0
- **Quality Issues**: Very large, synthetic (GPT-generated)
- **Recommended Preprocessing**: Sample subset, format as conversation turns

### 12. hf_oasst1 (OpenAssistant/oasst1)
- **Original Source**: OpenAssistant (Köpf et al., 2023)
- **Location**: `datasets/hf_oasst1.jsonl`
- **Format**: JSONL
- **Records**: ~60,000
- **Columns**: `message_id`, `parent_id`, `role`, `text`, `rank`, `lang`
- **Modalities**: Text (multi-turn conversation tree)
- **Task**: Conversation / RLHF
- **License**: Apache-2.0
- **Quality Issues**: Tree structure needs flattening, multiple languages
- **Recommended Preprocessing**: Extract conversation paths, filter English

### 13. hf_codealpaca (sahil2801/CodeAlpaca-20k)
- **Original Source**: CodeAlpaca (Chaudhary, 2023)
- **Location**: `datasets/hf_codealpaca.jsonl`
- **Format**: JSONL
- **Records**: ~20,000
- **Columns**: `instruction`, `input`, `output`
- **Modalities**: Text (code + natural language)
- **Task**: Code generation / Programming
- **License**: Apache-2.0
- **Quality Issues**: Code-specific, some incorrect solutions
- **Recommended Preprocessing**: Validate code syntax, filter by language

### 14. hf_evol_instruct (WizardLM/WizardLM_evol_instruct_70k)
- **Original Source**: WizardLM (Xu et al., 2023)
- **Location**: `datasets/hf_evol_instruct.jsonl`
- **Format**: JSONL
- **Records**: ~70,000
- **Columns**: `instruction`, `output`, `evol_instruction` (sometimes)
- **Modalities**: Text
- **Task**: Complex instruction following
- **License**: Apache-2.0
- **Quality Issues**: Evolved instructions may be unnatural
- **Recommended Preprocessing**: Quality filter, deduplicate

### 15. hf_wizardlm (WizardLM/WizardLM_evol_instruct_V2_196k)
- **Original Source**: WizardLM V2
- **Location**: `datasets/hf_wizardlm.jsonl`
- **Format**: JSONL
- **Records**: ~196,000
- **Columns**: `instruction`, `output`
- **Modalities**: Text
- **Task**: Complex instruction following
- **License**: Apache-2.0
- **Quality Issues**: Very large, similar to evol_instruct
- **Recommended Preprocessing**: Sample, deduplicate

### 16. hf_platypus (garage-bAInd/Open-Platypus)
- **Original Source**: Platypus (Lee et al., 2023)
- **Location**: `datasets/hf_platypus.jsonl`
- **Format**: JSONL
- **Records**: ~25,000
- **Columns**: `instruction`, `output`, `input`
- **Modalities**: Text (STEM-focused)
- **Task**: STEM reasoning
- **License**: Apache-2.0
- **Quality Issues**: STEM-specific
- **Recommended Preprocessing**: Tag by domain

### 17. hf_narrativeqa (deepmind/narrativeqa)
- **Original Source**: DeepMind (Kočiský et al., 2018)
- **Location**: `datasets/hf_narrativeqa.jsonl`
- **Format**: JSONL
- **Records**: ~1,500
- **Columns**: `question`, `answer`, `document` (summary), `document_id`
- **Modalities**: Text (long-form QA)
- **Task**: Reading comprehension / Long-context QA
- **License**: Apache-2.0
- **Quality Issues**: Small, requires long context
- **Recommended Preprocessing**: Chunk documents, create retrieval tasks

### 18. hf_openassistant (OpenAssistant/oasst1 - alternative)
- **Original Source**: OpenAssistant
- **Location**: `datasets/hf_openassistant.jsonl`
- **Format**: JSONL
- **Records**: ~10,000
- **Columns**: Similar to hf_oasst1
- **Modalities**: Text
- **Task**: Conversation
- **License**: Apache-2.0
- **Quality Issues**: Possible duplicate of hf_oasst1
- **Recommended Preprocessing**: Deduplicate

---

## Unified Training Dataset

- **Location**: `datasets/unified_training.jsonl`
- **Format**: JSONL
- **Records**: 226,601
- **Schema**: `{text, capability, source}`
- **Capability Distribution**:
  - Information Processing: 192,834 (85%)
  - Memory: 19,032 (8%)
  - Learning: 3,886 (2%)
  - Reasoning: 6,000 (3%)
  - Generation: 4,849 (2%)
  - Metacognition: 19,719 (9%)

**Note**: Heavy skew toward GOEMOTIONS (emotion classification). Needs rebalancing for general-purpose training.

---

## Missing Capability Datasets (Need Download)

| Capability | Missing Datasets |
|------------|------------------|
| Planning & Decision-Making | ALFWorld, WebShop, ScienceWorld |
| Autonomy & System Integration | ToolBench, API-Bank, Gorilla OpenFunctions |
| Long-context Memory | LongMem, LooGLE |
| Code Generation | CodeSearchNet, HumanEval, MBPP |
| Multimodal | LLaVA, COCO, VQA |

---

## Licensing Summary

| License | Datasets | Commercial Use |
|---------|----------|----------------|
| Apache-2.0 | GOEMOTIONS, pracooljain/go_emotions, ARC, UltraChat, OASST1, CodeAlpaca, Evol-Instruct, WizardLM, Platypus, NarrativeQA | ✅ Yes |
| MIT | GSM8K, KevSun/bigfivepersonalities | ✅ Yes |
| CC0 | BIG5, 16PF | ✅ Yes |
| CC-BY-4.0 | Fatima0923/Personality | ✅ Yes (attribution) |
| CC-BY-SA-3.0 | Dolly | ⚠️ ShareAlike |
| CC-BY-NC-4.0 | Alpaca | ❌ Non-commercial only |

**Important**: The MIT license for our code does NOT apply to third-party datasets. Each dataset retains its original license. Commercial users must filter out NC and SA datasets.