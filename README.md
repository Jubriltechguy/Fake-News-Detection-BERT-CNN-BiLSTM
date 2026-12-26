# Fake News Detection Using a Hybrid BERT-CNN-BiLSTM Deep Learning Approach



![Python](https://img.shields.io/badge/Python-3.10%2B-blue)

![PyTorch](https://img.shields.io/badge/Framework-PyTorch-red)

![Transformers](https://img.shields.io/badge/NLP-Hugging%20Face-yellow)

![Streamlit](https://img.shields.io/badge/Application-Streamlit-FF4B4B)

![Task](https://img.shields.io/badge/Task-Fake%20News%20Classification-green)



## 1. Project Overview



This project presents a research-oriented deep learning framework for binary fake news detection using the ISOT Fake News Dataset.



The study implements, evaluates and compares three transformer-based architectures:



1. BERT (Bidirectional Encoder Representations from Transformers).

2. BERT-CNN (BERT combined with a Convolutional Neural Network).

3. BERT-CNN-BiLSTM (BERT combined with CNN and Bidirectional Long Short-Term Memory).



The primary objective is to investigate how convolutional and recurrent neural network components can be integrated with BERT for news-text classification.



The project also includes \*\*VeriNews\*\*, an interactive Streamlit application that allows users to classify news articles using the trained models.



The application uses locally stored trained checkpoints for inference. It does not perform model retraining or simulate predictions.



## 2. Research Objectives



The project addresses the following objectives:



\- Develop a BERT-based baseline model for fake news classification.

\- Design a hybrid BERT-CNN architecture for extracting local contextual and sequential text features.

\- Develop a hybrid BERT-CNN-BiLSTM architecture to combine convolutional and bidirectional sequential feature learning.

\- Compare the performance of the three architectures using standard classification metrics.

\- Examine the effectiveness of the models using confusion matrices, classification reports and prediction error analysis.

\- Develop an interactive application for demonstrating the trained classification models.



## 3. Dataset Description



The study uses the \*\*ISOT Fake News Dataset\*\*, consisting of two categories:



\- Real news articles.

\- Fake news articles.



The original dataset contains 44,898 records distributed as follows:



| Class | Number of records |

|---|---:|

| Real | 21,417 |

| Fake | 23,481 |

| \*\*Total\*\* | \*\*44,898\*\* |



### 3.1 Data preprocessing and cleaning



The original dataset was subjected to preprocessing and duplicate handling.



The preprocessing procedure included:



\- HTML entity decoding.

\- Removal of HTML tags.

\- URL removal.

\- Reuters and AP dateline cleaning.

\- Removal of invisible characters.

\- Whitespace normalisation.

\- Separate cleaning of news titles and article bodies.

\- Combining titles and article bodies for model input.

\- Removal of blank article bodies.

\- Duplicate article-body removal.

\- Handling of conflicting-label article groups.

\- Grouping repeated headlines to reduce cross-split repetition.



After preprocessing and duplicate handling, \*\*38,315 usable articles\*\* remained.



### 3.2 Prepared dataset distribution



The dataset was divided into training, validation and testing partitions.



| Partition | Real | Fake | Total |

|---|---:|---:|---:|

| Training | 16,740 | 13,918 | 30,658 |

| Validation | 2,096 | 1,732 | 3,828 |

| Testing | 2,087 | 1,742 | 3,829 |

| \*\*Total\*\* | \*\*20,923\*\* | \*\*17,392\*\* | \*\*38,315\*\* |



The final test set contains 3,829 articles and was used to evaluate the three trained architectures.



## 4. Proposed Model Architectures



### 4.1 BERT Baseline



The baseline architecture uses the pretrained `bert-base-uncased` transformer model.



BERT processes the input news text and generates contextual representations that are used for binary classification.



### 4.2 BERT-CNN



The BERT-CNN architecture integrates convolutional neural network operations with BERT.



The architecture consists of:



1. BERT transformer backbone.

2. One-dimensional convolutional layer.

3. 128 convolutional filters.

4. Kernel size of 3.

5. ReLU activation.

6. Masked max pooling.

7. Dropout of 0.3.

8. Final classification layer.



The convolutional component is intended to capture local contextual patterns from BERT's token representations.



### 4.3 BERT-CNN-BiLSTM



The proposed hybrid architecture combines BERT, CNN and BiLSTM components.



Its main components include:



1. BERT transformer backbone.

2. One-dimensional convolutional layer.

3. 128 convolutional filters.

4. Kernel size of 3.

5. ReLU activation.

6. Bidirectional LSTM layer.

7. 64 hidden units per direction.

8. Masked max pooling.

9. Dropout of 0.3.

10. Final binary classification layer.



The architecture combines contextual representations from BERT, local feature extraction through CNN and bidirectional sequential feature learning through BiLSTM.



## 5. Experimental Configuration



The following configurations were used in the final evaluation:



| Parameter | Configuration |

|---|---|

| Dataset | ISOT Fake News Dataset |

| Pretrained backbone | bert-base-uncased |

| Maximum sequence length | 256 |

| Training batch size | 8 |

| Random seed | 42 |

| Deep learning framework | PyTorch |

| Transformer library | Hugging Face Transformers |

| Classification task | Binary classification |

| Class 0 | Real |

| Class 1 | Fake |

| Evaluation partition | Test set |

| Test samples | 3,829 |



The models were evaluated using the same prepared test partition to support a direct performance comparison.



## 6. Evaluation Metrics



The following metrics were used:



\- \*\*Accuracy:\*\* Measures the proportion of correctly classified news articles.

\- \*\*Precision:\*\* Measures the proportion of predicted positive cases that are correct.

\- \*\*Recall:\*\* Measures the proportion of actual positive cases correctly identified.

\- \*\*F1-score:\*\* Represents the harmonic mean of precision and recall.

\- \*\*Macro F1-score:\*\* Calculates the average F1-score across both classes without weighting by class frequency.



## 7. Experimental Results



### 7.1 Overall test performance



The following results were obtained from the final test evaluation involving 3,829 news articles.



| Model | Accuracy | Precision | Recall | F1-score | Macro F1 |

|---|---:|---:|---:|---:|---:|

| BERT | 99.87% | 99.94% | 99.77% | 99.86% | 99.87% |

| BERT-CNN | 99.87% | 100.00% | 99.71% | 99.86% | 99.87% |

| BERT-CNN-BiLSTM | 99.82% | 99.94% | 99.66% | 99.80% | 99.82% |



### 7.2 Comparative analysis



The experimental results indicate that all three architectures achieved high classification performance on the prepared test dataset.



Key observations include:



\- BERT and BERT-CNN achieved the highest test accuracy of approximately 99.87%.

\- BERT-CNN achieved 100% precision for the Fake class.

\- The baseline BERT model achieved slightly higher recall than the hybrid BERT-CNN-BiLSTM model.

\- The BERT-CNN-BiLSTM architecture achieved an accuracy of approximately 99.82%.

\- The additional BiLSTM component did not improve the overall test performance over the BERT and BERT-CNN models in this experiment.



These findings demonstrate that adding architectural components does not necessarily guarantee improved classification performance.



### 7.3 Classification reports and confusion matrices



Detailed classification reports, confusion matrices and test predictions for each architecture are available in:



`outputs/tables/`



The corresponding confusion matrix visualisations are available in:



`outputs/figures/evaluation/`



## 8. Visual Results



### 8.1 Model performance comparison



The following figures illustrate the comparative performance of the evaluated models.



\*\*Accuracy comparison\*\*



![Accuracy Comparison](outputs/figures/evaluation/07\_comparison\_accuracy.png)



\*\*Precision comparison\*\*



![Precision Comparison](outputs/figures/evaluation/07\_comparison\_precision.png)



\*\*Recall comparison\*\*



![Recall Comparison](outputs/figures/evaluation/07\_comparison\_recall.png)



\*\*F1-score comparison\*\*



![F1 Comparison](outputs/figures/evaluation/07\_comparison\_f1.png)



### 8.2 Confusion matrices



\*\*BERT\*\*



![BERT Confusion Matrix](outputs/figures/evaluation/07\_bert\_test\_confusion\_matrix.png)



\*\*BERT-CNN\*\*



![BERT-CNN Confusion Matrix](outputs/figures/evaluation/07\_bert\_cnn\_test\_confusion\_matrix.png)



\*\*BERT-CNN-BiLSTM\*\*



![BERT-CNN-BiLSTM Confusion Matrix](outputs/figures/evaluation/07\_bert\_cnn\_bilstm\_test\_confusion\_matrix.png)



### 8.3 Training visualisations



Training and validation curves for the three architectures are available in:



\- `outputs/figures/training/`

\- `outputs/figures/eda/`



These directories contain training curves, validation metrics, loss visualisations and exploratory data analysis figures.



## 9. VeriNews: Interactive Fake News Detection Application



\*\*VeriNews\*\* is a Streamlit application developed to demonstrate the trained models.



The application allows users to enter a news headline and article body and obtain a classification result.



### Application features



\- Selection between BERT, BERT-CNN and BERT-CNN-BiLSTM.

\- News headline input.

\- News article text input.

\- Real news or fake news prediction.

\- Predicted class probabilities.

\- Confidence display.

\- Token count information.

\- Processing and model diagnostics.

\- CPU and CUDA inference support, depending on the available environment.



The application uses the same text-cleaning approach implemented during the research preprocessing stage.



\*\*Important:\*\* VeriNews is a text classification demonstration system. It does not independently verify news stories against authoritative sources, establish factual truth or replace professional fact-checking.



## 10. Project Structure



```text

Fake-News-Detection-BERT-CNN-BiLSTM/

â”‚

â”œâ”€â”€ app.py

â”œâ”€â”€ requirements\_streamlit.txt

â”œâ”€â”€ README.md

â”œâ”€â”€ .gitignore

â”‚

â”œâ”€â”€ data/

â”‚   â””â”€â”€ Dataset files (excluded from GitHub)

â”‚

â”œâ”€â”€ models/

â”‚   â”œâ”€â”€ bert/

â”‚   â”œâ”€â”€ bert\_cnn/

â”‚   â””â”€â”€ bert\_cnn\_bilstm/

â”‚

â”œâ”€â”€ notebooks/

â”‚   â”œâ”€â”€ 01\_data\_loading\_colab.ipynb

â”‚   â”œâ”€â”€ 02\_exploratory\_data\_analysis\_colab.ipynb

â”‚   â”œâ”€â”€ 03\_data\_preprocessing\_colab.ipynb

â”‚   â”œâ”€â”€ 04\_bert\_baseline\_colab\_v2.ipynb

â”‚   â”œâ”€â”€ 05\_bert\_cnn\_colab\_v2.ipynb

â”‚   â”œâ”€â”€ 06\_bert\_cnn\_bilstm\_colab\_v2.ipynb

â”‚   â””â”€â”€ 07\_final\_model\_evaluation\_colab\_v2.ipynb

â”‚

â”œâ”€â”€ outputs/

â”‚   â”œâ”€â”€ figures/

â”‚   â”‚   â”œâ”€â”€ eda/

â”‚   â”‚   â”œâ”€â”€ training/

â”‚   â”‚   â””â”€â”€ evaluation/

â”‚   â”‚

â”‚   â”œâ”€â”€ reports/

â”‚   â””â”€â”€ tables/

â”‚

â””â”€â”€ src/

&#x20;   â”œâ”€â”€ bert\_cnn\_model.py

&#x20;   â”œâ”€â”€ bert\_cnn\_bilstm\_model.py

&#x20;   â””â”€â”€ preprocessing.py

```



## 11. Installation and Usage



### 11.1 Clone the repository



```bash

git clone https://github.com/Jubriltechguy/Fake-News-Detection-BERT-CNN-BiLSTM.git

```



Navigate into the project directory:



```bash

cd Fake-News-Detection-BERT-CNN-BiLSTM

```



### 11.2 Create a virtual environment



```bash

python -m venv .venv

```



Activate the environment on Windows:



```powershell

.venv\\Scripts\\activate

```



### 11.3 Install dependencies



```bash

pip install -r requirements\_streamlit.txt

```



### 11.4 Obtain the trained model weights



The large trained `.safetensors` checkpoint files are excluded from this GitHub repository because of their size.



The application requires the corresponding trained checkpoints to be placed in these directories:



```text

models/

â”œâ”€â”€ bert/

â”‚   â””â”€â”€ model.safetensors

â”‚

â”œâ”€â”€ bert\_cnn/

â”‚   â””â”€â”€ model.safetensors

â”‚

â””â”€â”€ bert\_cnn\_bilstm/

&#x20;   â””â”€â”€ model.safetensors

```



The checkpoints must match the corresponding model architectures and configuration files. Without them, the application cannot perform trained-model inference.



### 11.5 Run the Streamlit application



After obtaining and placing the required model checkpoints, run:



```bash

streamlit run app.py

```



The application will open in your browser.



## 12. Research Outputs and Reproducibility



The repository contains the experimental notebooks and generated research outputs used in the project.



The notebooks cover:



1. Data loading.

2. Exploratory data analysis.

3. Data preprocessing.

4. BERT baseline implementation.

5. BERT-CNN implementation.

6. BERT-CNN-BiLSTM implementation.

7. Final model evaluation.



The `outputs/reports/` directory contains experiment reports and preprocessing documentation in JSON format.



The `outputs/tables/` directory contains training histories, validation results, test predictions, classification reports, confusion matrices and comparative evaluation tables.



The `outputs/figures/` directory contains the corresponding visualisations.



These materials support inspection of the experimental workflow and reported results.



## 13. Limitations



Despite the high test performance, several limitations should be considered:



\- The models were evaluated using the ISOT Fake News Dataset, and their performance may differ on news articles from other datasets or real-world sources.

\- Dataset-specific patterns may influence classification performance.

\- High test accuracy does not establish generalisation to unseen news publishers, topics or time periods.

\- The system analyses textual content and does not independently verify claims against external evidence.

\- The trained model checkpoint files are not included in the GitHub repository because of their large storage requirements.



Further research could investigate cross-dataset evaluation, temporal generalisation, explainability methods and robustness against changes in writing style and news distribution.



## 14. Technologies Used



\- Python

\- PyTorch

\- Hugging Face Transformers

\- BERT

\- Convolutional Neural Networks

\- Bidirectional LSTM

\- Scikit-learn

\- Pandas

\- NumPy

\- Matplotlib

\- Streamlit

\- Safetensors

\- Jupyter Notebook



## 15. Author



\*\*Alabi Ayodeji Jubril\*\*



Computer Science Researcher | Machine Learning and Deep Learning



GitHub: [@Jubriltechguy](https://github.com/Jubriltechguy)



GitHub Repository: [Fake News Detection Using BERT-CNN-BiLSTM](https://github.com/Jubriltechguy/Fake-News-Detection-BERT-CNN-BiLSTM)



## 16. Acknowledgement



The study uses the ISOT Fake News Dataset for experimental investigation of fake news classification.



The project also builds on the pretrained BERT architecture and the open-source deep learning ecosystem provided by PyTorch and Hugging Face.



## 17. Disclaimer



This project was developed for academic research, experimentation and educational demonstration.



Predictions generated by the system should not be treated as definitive evidence that a news article is true or false. Users should consult reliable sources and independent fact-checking organisations when verifying information.



\---



\*\*Developed by Alabi Ayodeji Jubril\*\*


