\# Fake News Detection Using a Hybrid BERT–CNN–BiLSTM Deep Learning Approach



!\[Python](https://img.shields.io/badge/Python-3.10%2B-blue)

!\[PyTorch](https://img.shields.io/badge/Framework-PyTorch-red)

!\[Hugging Face](https://img.shields.io/badge/NLP-Hugging%20Face-yellow)

!\[Streamlit](https://img.shields.io/badge/Application-Streamlit-FF4B4B)

!\[Task](https://img.shields.io/badge/Task-Fake%20News%20Classification-green)



A research-oriented deep learning project for binary news-text classification using the ISOT Fake News Dataset. The study implements and compares three BERT-based architectures: BERT, BERT-CNN, and a hybrid BERT-CNN-BiLSTM model.



The project also includes \*\*VeriNews\*\*, an interactive Streamlit application that allows users to classify news articles using the trained models.



> \*\*Research note:\*\* The reported performance is based on the prepared ISOT test partition. These results should not be interpreted as evidence of universal misinformation detection capability or independent factual verification.



\---



\## Table of Contents



1\. Project Overview

2\. Research Objectives

3\. Dataset Description

4\. Data Preprocessing

5\. Feature Extraction and Engineering

6\. Model Architectures

7\. Model Training and Evaluation

8\. Experimental Results

9\. Comparative Model Performance

10\. Prediction Workflow

11\. VeriNews Application

12\. Repository Structure

13\. Technologies and Libraries

14\. Installation and Setup

15\. Running the Project

16\. Research Contributions

17\. Limitations and Future Improvements

18\. Author

19\. References and Dataset Citation



\## 1. Project Overview



The increasing availability of online news platforms has made the dissemination of misleading and fabricated information a significant concern.



This project investigates the application of transformer-based language representations and deep learning architectures for automated classification of news articles into two categories:



\- Real News

\- Fake News



Three architectures were implemented and evaluated:



\*\*1. BERT Baseline\*\*



A pretrained BERT model with a two-class sequence-classification head.



\*\*2. BERT-CNN\*\*



A hybrid architecture combining BERT contextual representations with a one-dimensional convolutional neural network for local feature extraction.



\*\*3. BERT-CNN-BiLSTM\*\*



The proposed hybrid architecture integrates BERT, CNN and bidirectional LSTM layers to capture contextual representations, local sequence patterns and bidirectional sequential information.



The models were developed using PyTorch and Hugging Face Transformers.



The project also provides an interactive Streamlit application called \*\*VeriNews\*\*, which enables users to submit news headlines and article text and obtain predictions from the trained models.



\### Class Mapping



| Label | Class |

|---|---|

| 0 | Real |

| 1 | Fake |



\## 2. Research Objectives



The main objectives are:



\- To investigate deep learning approaches for automated fake news classification.

\- To prepare and analyse the ISOT Fake News Dataset.

\- To establish a pretrained BERT classification baseline.

\- To develop a BERT-CNN architecture for local feature extraction.

\- To implement a BERT-CNN-BiLSTM hybrid architecture.

\- To compare the predictive performance of the three architectures.

\- To evaluate the models using classification metrics and confusion matrices.

\- To develop an interactive application for demonstrating news-text classification.



\## 3. Dataset Description



\### ISOT Fake News Dataset



The study uses the \*\*ISOT Fake News Dataset\*\*, which contains labelled real and fake news articles.



The dataset is commonly distributed through two CSV files:



\- `Fake.csv`

\- `True.csv`



The original dataset used in this project contained 44,898 records.



| Class | Number of records |

|---|---:|

| Real | 21,417 |

| Fake | 23,481 |

| \*\*Total\*\* | \*\*44,898\*\* |



After preprocessing and duplicate handling, 38,315 usable articles remained.



\### Prepared Dataset Distribution



| Partition | Real | Fake | Total |

|---|---:|---:|---:|

| Training | 16,740 | 13,918 | 30,658 |

| Validation | 2,096 | 1,732 | 3,828 |

| Testing | 2,087 | 1,742 | 3,829 |

| \*\*Total\*\* | \*\*20,923\*\* | \*\*17,392\*\* | \*\*38,315\*\* |



The dataset partitions were exported separately to support model development and evaluation.



\*\*Dataset source:\*\* \[ISOT Fake and Real News Dataset – Kaggle](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)



The dataset-provided labels were used for supervised classification. They should not be interpreted as independent fact-checking verdicts.



\## 4. Data Preprocessing



Data preprocessing was implemented to improve text consistency and prepare the dataset for transformer-based classification.



The implemented operations included:



1\. Loading and inspecting the real and fake news records.

2\. Decoding HTML entities.

3\. Removing HTML tags.

4\. Removing URLs.

5\. Removing selected Reuters/AP dateline patterns and Reuters occurrences.

6\. Removing selected invisible characters.

7\. Normalising repeated whitespace.

8\. Cleaning headlines and article bodies separately.

9\. Combining headlines and article bodies into a unified model input.

10\. Removing records with blank article bodies or empty normalised text.

11\. Identifying and removing duplicate article bodies.

12\. Removing records associated with conflicting-label body groups.

13\. Grouping repeated headlines to reduce the possibility of repeated headline groups appearing across different partitions.

14\. Exporting cleaned data and training, validation and test partitions.



The recorded preprocessing output reported:



| Preprocessing measure | Count |

|---|---:|

| Original records | 44,898 |

| Blank article bodies removed | 715 |

| Duplicate bodies removed | 5,868 |

| Remaining usable articles | 38,315 |



\## 5. Feature Extraction and Engineering



The project uses the tokenizer associated with the pretrained BERT model rather than conventional TF-IDF or manually constructed bag-of-words features.



| Component | Configuration |

|---|---|

| Tokenizer | BERT WordPiece tokenizer |

| Pretrained model | `bert-base-uncased` |

| Input | Cleaned headline and article body |

| Maximum sequence length | 256 tokens |

| Truncation | Enabled |

| Padding | Dynamic batch padding |

| Attention mask | Enabled |

| Contextual representation | BERT hidden states |



The tokenised input is converted into input IDs and attention masks before being passed to the selected model.



For the hybrid architectures, BERT contextual token representations are subsequently processed by convolutional and recurrent layers.



\## 6. Model Architectures



\### 6.1 BERT Baseline



The baseline model uses the pretrained `bert-base-uncased` architecture with a two-class sequence-classification head.



\*\*Architecture:\*\*



`Input Text → BERT → Classification Head → Real/Fake Prediction`



| Parameter | Configuration |

|---|---|

| Backbone | `bert-base-uncased` |

| Maximum sequence length | 256 |

| Output classes | 2 |

| Per-device batch size | 8 |

| Gradient accumulation | 2 steps |

| Effective batch size | 16 |

| Maximum epochs | 3 |

| Optimizer | AdamW |

| Learning rate | 2e-5 |

| Weight decay | 0.01 |

| Learning-rate schedule | Linear with warm-up |

| Early-stopping patience | 2 |

| Mixed precision | Enabled |



\*\*Purpose:\*\* Establish a pretrained transformer baseline for binary news classification.



\### 6.2 BERT-CNN



The BERT-CNN architecture combines contextual representations from BERT with convolutional feature extraction.



\*\*Architecture:\*\*



`Input Text → BERT → Conv1D → ReLU → Masked Max Pooling → Classifier`



| Parameter | Configuration |

|---|---|

| BERT backbone | `bert-base-uncased` |

| CNN filters | 128 |

| Kernel size | 3 |

| Dropout | 0.3 |

| Maximum sequence length | 256 |

| Batch size | 8 |

| Gradient accumulation | 2 steps |

| Maximum epochs | 3 |

| Optimizer | AdamW |

| Learning rate | 2e-5 |

| Weight decay | 0.01 |

| Early-stopping patience | 2 |



\*\*Purpose:\*\* Extend BERT contextual representations with convolutional processing to capture local sequence patterns.



\### 6.3 BERT-CNN-BiLSTM (Proposed Hybrid)



The proposed hybrid architecture integrates BERT, a one-dimensional CNN and a bidirectional LSTM.



\*\*Architecture:\*\*



`Input Text → BERT → Conv1D → ReLU → BiLSTM → Masked Max Pooling → Dropout → Linear Classifier`



| Parameter | Configuration |

|---|---|

| BERT backbone | `bert-base-uncased` |

| CNN filters | 128 |

| CNN kernel size | 3 |

| BiLSTM hidden size | 64 per direction |

| BiLSTM layers | 1 |

| Directionality | Bidirectional |

| Pooling | Masked max pooling |

| Dropout | 0.3 |

| Maximum sequence length | 256 |

| Batch size | 8 |

| Gradient accumulation | 2 steps |

| Effective batch size | 16 |

| Maximum epochs | 3 |

| Optimizer | AdamW |

| Learning rate | 2e-5 |

| Weight decay | 0.01 |

| Learning-rate schedule | Linear with warm-up |

| Early-stopping patience | 2 |



The BiLSTM processes convolutional features in both forward and backward directions. Masked pooling excludes padded sequence positions when aggregating features.



The final classifier produces two output logits corresponding to Real and Fake news.



\## 7. Model Training and Evaluation



The models were trained independently using the prepared training partition and monitored using the validation partition.



The test partition was reserved for final evaluation.



Common experimental settings included:



\- Random seed: 42

\- Maximum sequence length: 256

\- Batch size: 8

\- Gradient accumulation: 2 steps

\- Effective batch size: 16

\- Optimizer: AdamW

\- Learning rate: 2e-5

\- Weight decay: 0.01

\- Maximum epochs: 3

\- Linear learning-rate scheduling with warm-up

\- Mixed-precision training



Training was performed in a CUDA-enabled Google Colab environment.



\### Evaluation Metrics



The following measures were used:



\- Accuracy

\- Precision

\- Recall

\- F1-score

\- Macro-average F1-score

\- Weighted-average F1-score

\- Confusion matrix



These metrics provide information about overall classification performance and class-specific prediction behaviour.



\## 8. Experimental Results



\### 8.1 Final Test Performance



The final evaluation was conducted using 3,829 test articles.



| Model | Accuracy | Precision | Recall | F1-score | Macro F1 |

|---|---:|---:|---:|---:|---:|

| BERT | 99.87% | 99.94% | 99.77% | 99.86% | 99.87% |

| BERT-CNN | 99.87% | 100.00% | 99.71% | 99.86% | 99.87% |

| BERT-CNN-BiLSTM | 99.82% | 99.94% | 99.66% | 99.80% | 99.82% |



\### 8.2 BERT Classification Report



| Class | Precision | Recall | F1-score | Support |

|---|---:|---:|---:|---:|

| Real | 99.81% | 99.95% | 99.88% | 2,087 |

| Fake | 99.94% | 99.77% | 99.86% | 1,742 |

| Macro Average | 99.88% | 99.86% | 99.87% | 3,829 |

| Weighted Average | 99.87% | 99.87% | 99.87% | 3,829 |



\### 8.3 BERT-CNN Classification Report



| Class | Precision | Recall | F1-score | Support |

|---|---:|---:|---:|---:|

| Real | 99.76% | 100.00% | 99.88% | 2,087 |

| Fake | 100.00% | 99.71% | 99.86% | 1,742 |

| Macro Average | 99.88% | 99.86% | 99.87% | 3,829 |

| Weighted Average | 99.87% | 99.87% | 99.87% | 3,829 |



\### 8.4 BERT-CNN-BiLSTM Classification Report



| Class | Precision | Recall | F1-score | Support |

|---|---:|---:|---:|---:|

| Real | 99.71% | 99.95% | 99.83% | 2,087 |

| Fake | 99.94% | 99.66% | 99.80% | 1,742 |

| Macro Average | 99.83% | 99.80% | 99.82% | 3,829 |

| Weighted Average | 99.82% | 99.82% | 99.82% | 3,829 |



\## 9. Comparative Model Performance



The experimental results indicate that BERT and BERT-CNN achieved the highest recorded test accuracy of 99.87%.



The BERT-CNN-BiLSTM model achieved 99.82%.



These results demonstrate that introducing additional CNN and BiLSTM components did not improve test accuracy over the BERT baseline in this particular experiment.



The BERT-CNN model achieved 100% precision for the Fake class, while BERT achieved a slightly higher recall for the Fake class than the other models.



The results should be interpreted in the context of the dataset, experimental setup and test partition.



Very high benchmark performance does not establish generalisation to independent datasets or contemporary news sources.



\## 10. Prediction Workflow



The classification workflow consists of the following stages:



1\. The user enters a news headline and article body.

2\. The application applies the implemented text-cleaning procedure.

3\. The headline and article body are combined into model text.

4\. The saved BERT tokenizer converts the text into token IDs and attention masks.

5\. The selected trained model processes the tokenised input.

6\. The model generates logits for the Real and Fake classes.

7\. Softmax converts the logits into probability scores.

8\. The predicted class and associated probability scores are displayed.



The application supports the three trained architectures.



\## 11. VeriNews Application



\*\*VeriNews\*\* is the Streamlit-based demonstration application developed for this project.



It provides an interactive interface for classifying news articles using the saved model checkpoints.



\### Application Features



\- Interactive news headline and article input.

\- Selection between BERT, BERT-CNN and BERT-CNN-BiLSTM.

\- Local loading of trained model weights.

\- Automatic text preprocessing.

\- Real News and Fake News predictions.

\- Probability scores for both classes.

\- Model confidence display.

\- Token count and maximum sequence-length information.

\- Processing details for the submitted text.

\- CPU and CUDA inference support.

\- Model file diagnostics.



\### Model Loading



The application loads the trained checkpoints from the local `models` directory.



It does not substitute untrained model weights or perform model retraining during inference.



\### Running VeriNews



From the project root:



```bash

streamlit run app.py

```



The application will display a local URL through which the interface can be accessed.



\## 12. Repository Structure



The project is organised as follows:



```text

fake\_news\_detection\_v2/

│

├── app.py

├── requirements\_streamlit.txt

├── README.md

│

├── data/

│   ├── Fake.csv

│   ├── True.csv

│   ├── combined\_raw\_labeled.csv

│   ├── cleaned\_all.csv

│   ├── train.csv

│   ├── validation.csv

│   └── test.csv

│

├── models/

│   ├── bert/

│   │   ├── config.json

│   │   ├── model.safetensors

│   │   ├── tokenizer.json

│   │   └── tokenizer\_config.json

│   │

│   ├── bert\_cnn/

│   │   ├── architecture.json

│   │   ├── model.safetensors

│   │   ├── tokenizer.json

│   │   ├── tokenizer\_config.json

│   │   └── backbone\_config/

│   │

│   └── bert\_cnn\_bilstm/

│       ├── architecture.json

│       ├── model.safetensors

│       ├── tokenizer.json

│       ├── tokenizer\_config.json

│       └── backbone\_config/

│

├── notebooks/

│   ├── 01\_data\_loading\_colab.ipynb

│   ├── 02\_exploratory\_data\_analysis\_colab.ipynb

│   ├── 03\_data\_preprocessing\_colab.ipynb

│   ├── 04\_bert\_baseline\_colab\_v2.ipynb

│   ├── 05\_bert\_cnn\_colab\_v2.ipynb

│   ├── 06\_bert\_cnn\_bilstm\_colab\_v2.ipynb

│   └── 07\_final\_model\_evaluation\_colab\_v2.ipynb

│

├── src/

│   ├── preprocessing.py

│   ├── bert\_cnn\_model.py

│   └── bert\_cnn\_bilstm\_model.py

│

└── outputs/

&#x20;   ├── figures/

&#x20;   │   ├── eda/

&#x20;   │   ├── training/

&#x20;   │   └── evaluation/

&#x20;   │

&#x20;   ├── reports/

&#x20;   │   ├── 01\_data\_loading\_report.json

&#x20;   │   ├── 02\_eda\_report.json

&#x20;   │   ├── 03\_preprocessing\_manifest.json

&#x20;   │   ├── 04\_bert\_experiment.json

&#x20;   │   ├── 05\_bert\_cnn\_experiment.json

&#x20;   │   ├── 06\_bert\_cnn\_bilstm\_experiment.json

&#x20;   │   └── 07\_final\_test\_report.json

&#x20;   │

&#x20;   └── tables/

```



\*Note: Large raw and processed datasets may be excluded from the public GitHub repository. The directory listing above documents the local research project.\*



\## 13. Technologies and Libraries Used



| Technology | Purpose |

|---|---|

| Python | Main programming language |

| PyTorch | Deep learning implementation |

| Hugging Face Transformers | BERT model and tokenizer |

| BERT | Contextual language representation |

| CNN | Local feature extraction |

| BiLSTM | Bidirectional sequence modelling |

| scikit-learn | Model evaluation and metrics |

| pandas | Dataset preparation |

| NumPy | Numerical operations |

| Matplotlib | Data and training visualisations |

| Streamlit | Interactive application |

| safetensors | Model-weight storage |

| Google Colab | GPU-based model training |



\## 14. Installation and Setup



\### Clone the repository



```bash

git clone https://github.com/Jubriltechguy/fake-news-detection.git

cd fake-news-detection

```



Replace the repository URL if the final GitHub repository uses another name.



\### Create a virtual environment



```bash

python -m venv .venv

```



Activate it on Windows PowerShell:



```powershell

.venv\\Scripts\\Activate.ps1

```



\### Install dependencies



```bash

pip install -r requirements\_streamlit.txt

```



The application dependencies include:



```text

streamlit>=1.40,<2

transformers==5.18.0

torch>=2.2

safetensors>=0.4

```



Install a compatible PyTorch build for your CPU or CUDA environment if necessary.



\## 15. Running the Project



\### Running the Streamlit application



Ensure the trained model folders are available under `models/`, then execute:



```bash

streamlit run app.py

```



\### Running the research notebooks



The notebooks can be opened in Jupyter Notebook or Google Colab.



Recommended execution order:



1\. `01\_data\_loading\_colab.ipynb` – Dataset loading and initial inspection.

2\. `02\_exploratory\_data\_analysis\_colab.ipynb` – Exploratory data analysis.

3\. `03\_data\_preprocessing\_colab.ipynb` – Text cleaning and dataset preparation.

4\. `04\_bert\_baseline\_colab\_v2.ipynb` – BERT baseline training.

5\. `05\_bert\_cnn\_colab\_v2.ipynb` – BERT-CNN training.

6\. `06\_bert\_cnn\_bilstm\_colab\_v2.ipynb` – Hybrid model training.

7\. `07\_final\_model\_evaluation\_colab\_v2.ipynb` – Final model evaluation and comparison.



The original training workflow uses Google Colab and Google Drive paths. These paths may need modification for local execution.



\## 16. Research Contributions and Significance



This research project provides an implementation-based comparison of three BERT-centred deep learning architectures for fake news classification.



The main contributions include:



\- Implementation of a pretrained BERT baseline for news classification.

\- Development of a BERT-CNN architecture for contextual and local feature extraction.

\- Implementation of a BERT-CNN-BiLSTM hybrid architecture.

\- Comparative evaluation of the three models using a common prepared dataset.

\- Analysis of class-specific classification performance.

\- Generation of training, validation and evaluation outputs.

\- Development of VeriNews as an interactive demonstration application.



The experimental findings also demonstrate that increased architectural complexity does not necessarily produce improved benchmark performance.



\## 17. Limitations and Future Improvements



\### Limitations



1\. \*\*Dataset dependence:\*\* The experiments use the ISOT Fake News Dataset. Generalisation to other independent datasets has not been established.

2\. \*\*Potential dataset-specific patterns:\*\* Very high benchmark scores may partly reflect stylistic, topical or source-related regularities.

3\. \*\*No external validation:\*\* Independent cross-dataset evaluation has not been reported.

4\. \*\*Binary classification:\*\* The models classify news into Real and Fake categories and do not represent intermediate or partially misleading information.

5\. \*\*Text-only classification:\*\* Images, videos, audio and social-media propagation are not analysed.

6\. \*\*Sequence truncation:\*\* The maximum input sequence length is 256 tokens, meaning information beyond the limit may be omitted.

7\. \*\*No independent fact verification:\*\* The application predicts learned textual patterns and does not retrieve evidence or verify claims against authoritative sources.

8\. \*\*No user-facing explainability:\*\* LIME and SHAP explanations are not implemented in the reviewed application.



\### Future Improvements



\- Evaluate models using independent fake news datasets.

\- Conduct cross-dataset generalisation experiments.

\- Investigate source-related and publisher-related confounding.

\- Explore longer-context transformer architectures.

\- Evaluate inference speed and computational requirements.

\- Investigate model calibration and uncertainty estimation.

\- Integrate external evidence retrieval as a separate fact-checking component.

\- Explore post-hoc explainability techniques such as LIME and SHAP.

\- Improve robustness against evolving misinformation patterns.



\## 18. Author



\*\*Alabi Ayodeji Jubril\*\*



MSc Computer Science



\*\*Research Interests:\*\* Machine Learning, Deep Learning, Natural Language Processing and Artificial Intelligence.



\*\*GitHub:\*\* \[Jubriltechguy](https://github.com/Jubriltechguy)



\## 19. References and Dataset Citation



\### Dataset



Kaggle. (n.d.). \*Fake and real news dataset\* \[Data set].



https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset



\### Model and Framework References



Devlin, J., Chang, M.-W., Lee, K., \& Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. \*Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies\*, 4171–4186. https://doi.org/10.18653/v1/N19-1423



Hochreiter, S., \& Schmidhuber, J. (1997). Long short-term memory. \*Neural Computation, 9\*(8), 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735



PyTorch. (n.d.). \*PyTorch documentation\*. https://pytorch.org/docs/



Hugging Face. (n.d.). \*Transformers documentation\*. https://huggingface.co/docs/transformers



Streamlit. (n.d.). \*Streamlit documentation\*. https://docs.streamlit.io/



\---



\### Disclaimer



VeriNews is an academic research demonstration of machine-learning-based news-text classification. Its predictions should not be treated as definitive judgements about the truthfulness of news articles. Important claims should always be verified using reliable and independent sources.

