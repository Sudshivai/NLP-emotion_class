# Emotion Classification in English and Hindi

This project focuses on multi-label emotion classification for both English and Hindi text. It leverages state-of-the-art transformer models to predict emotions such as anger, disgust, fear, joy, sadness, and surprise.

## Project Structure

- `44code/`
  - `nlphw3_eng.ipynb`: Jupyter notebook for English emotion classification.
  - `NLP_hw3_hindi.ipynb`: Jupyter notebook for Hindi emotion classification.
- `44-report/`
  - `nlphw3eng_report.pdf`: Detailed report for the English classification task.
  - `NLP_hindi_report.pdf`: Detailed report for the Hindi classification task.
- `eng.csv`: Dataset for English emotion classification (not included).
- `hin.csv`: Dataset for Hindi emotion classification (not included).

## English Emotion Classification

### Objective

To classify English text into multiple emotion categories using a fine-tuned RoBERTa model.

### Methodology

- **Model:** A pre-trained `roberta-base` model was fine-tuned for multi-label sequence classification.
- **Dataset:** A dataset of 2,767 labeled English sentences was used, split into training (70%), validation (15%), and testing (15%) sets.
- **Preprocessing:** Text was tokenized using `RobertaTokenizer` with minimal other preprocessing.
- **Training:** The model was trained using the AdamW optimizer, a Cosine Annealing learning rate scheduler, and early stopping based on the validation F1-macro score.

### Results

The model achieved a **macro F1-score of 0.8337** on the test set, showing a significant improvement over baseline models.

### Interpretability

- **LIME (Local Interpretable Model-agnostic Explanations):** Used to highlight the words most influential for each emotion prediction.
- **BertViz:** Used to visualize the model's attention distribution, confirming that it focuses on relevant words in the sentence.

## Hindi Emotion Classification

### Objective

To classify Hindi text into six emotion categories using a fine-tuned XLM-RoBERTa model with a custom attention mechanism.

### Methodology

- **Model:** A pre-trained `xlm-roberta-base` model was adapted with a custom attention pooling mechanism for multi-label classification.
- **Dataset:** A `hin.csv` file containing Hindi text with multi-label emotion annotations was used.
- **Loss Function:** A weighted `BCEWithLogitsLoss` was used to address class imbalance, which proved to be more effective than the default unweighted loss.
- **Training:** The model was trained for 5 epochs with an 80/20 train-test split.

### Results

The model achieved a **macro F1-score of 0.7842**, demonstrating its effectiveness in handling class imbalance and classifying emotions in Hindi text.

### Interpretability

- **Attention Analysis:** The custom attention mechanism was analyzed to understand which tokens the model focuses on. The analysis revealed that the model prioritizes semantically rich tokens (nouns) and structural elements (punctuation).
- **Shortcut Detection:** The analysis also included detection of potential shortcut learning, such as over-reliance on punctuation or common words.

## Conclusion

This project successfully demonstrates the application of transformer-based models for multi-label emotion classification in both English and Hindi. The use of fine-tuned models like RoBERTa and XLM-RoBERTa, combined with techniques for handling class imbalance and interpreting model behavior, led to high-performance and robust classifiers.

## How to Run

1.  Ensure you have Python and the necessary libraries installed (as listed in the notebooks).
2.  Place the `eng.csv` and `hin.csv` datasets in the appropriate directory.
3.  Run the Jupyter notebooks `nlphw3_eng.ipynb` and `NLP_hw3_hindi.ipynb` to reproduce the experiments.
