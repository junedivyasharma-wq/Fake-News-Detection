# Fake News Detection
 
A machine learning project that classifies news articles as fake or real. The article text is converted into numbers with TF-IDF, and three models are compared: Logistic Regression, Decision Tree and Random Forest.
 
A large part of this project is about data quality. Before training, I checked the dataset and found data leakage, duplicate articles and empty texts. The results below are reported after fixing these problems.
 
## Table of Contents
 
- [Dataset](#dataset)
- [Project Workflow](#project-workflow)
- [Models](#models)
- [Results](#results)
- [Limitations](#limitations)
- [How to Run](#how-to-run)
- [Repository Structure](#repository-structure)
- [Tech Stack](#tech-stack)
- [Dataset Credit](#dataset-credit)
 
## Dataset
 
- **Name:** ISOT Fake News Dataset (also on Kaggle as "Fake and Real News Dataset")
- **Size:** 44,898 articles
- **Topics:** mostly US politics and world news
- **Time period:** mostly 2016 and 2017
- **Language:** English
 
### Files
 
| File | Label used here | Articles | Source of the articles |
|---|---|---|---|
| Fake.csv | 0 (fake) | 23,481 | Websites flagged as unreliable by PolitiFact and Wikipedia |
| True.csv | 1 (real) | 21,417 | Reuters.com (a news agency) |
 
### Columns
 
| Column | Description | Used in this project |
|---|---|---|
| title | Headline of the article | No |
| text | Full body text of the article | Yes |
| subject | Category of the article (for example politicsNews, worldnews, politics, left-news) | No |
| date | Publication date | No |
 
Only the `text` column is used as input to the model. The `subject` column was dropped on purpose: its values are different for the two classes (for example, `politicsNews` and `worldnews` appear only in the real articles), so a model could guess the label from the subject alone without reading the article.
 
### Problems Found in the Dataset
 
I checked the data before training and found these issues:
 
| Problem | What I found | What I did |
|---|---|---|
| Source-tag leakage | The word "Reuters" appears in 99.8% of real articles but only 1.4% of fake articles. Real articles also start with a dateline such as "WASHINGTON (Reuters) -". A model can score high just by looking for this tag. | Removed the dateline and the word "Reuters" from every article |
| Duplicate articles | About 5,600 duplicate rows, almost all in the fake class. If the same article is in both the training and the test set, the accuracy becomes inflated. | Dropped the duplicates |
| Empty texts | 631 rows with no text (630 fake, 1 real) | Dropped them |
| Image credit lines | Phrases like "Featured image via" appear mostly in fake articles | Removed them |
 
### Dataset After Cleaning
 
- About 38.6K articles remain, roughly 45% fake and 55% real.
- 20 articles (10 fake and 10 real) were kept aside for manual testing and never used for training.
- The rest was split 75% train and 25% test (the test set has 9,643 articles) using a stratified split, so both sets have the same class ratio.
 
The dataset files are not included in this repository. Please download them from the Kaggle link above.
 
## Project Workflow
 
1. Load Fake.csv and True.csv, add a label column (0 = fake, 1 = real) and keep only the text and the label.
2. Check the data: Reuters share per class, empty rows and duplicate rows.
3. Remove empty and duplicate rows.
4. Clean the text (see the steps below).
5. Keep 10 fake and 10 real articles aside for manual testing.
6. Split into train and test sets (`test_size=0.25`, `random_state=42`, `stratify=y`).
7. Apply TF-IDF: fit on the training text only, then transform the test text, so no information from the test set leaks into training.
8. Train three models and compare train and test accuracy.
9. Analyse the results: classification report, confusion matrix and the words the model relies on most.
10. Test manually on the 20 held-out articles and on some hand-written examples.
 
### Text Cleaning Steps
 
- Convert to lowercase
- Remove the dateline "CITY (Reuters) -" at the start of an article, and the word "Reuters"
- Remove image-credit lines ("featured image", "image via", "photo by", "Getty Images")
- Remove text inside square brackets, URLs and HTML tags
- Remove punctuation
- Remove words that contain digits
- Collapse extra spaces and new lines
- Remove English stop words (done by the TF-IDF vectorizer)
 
## Models
 
| Model | Why it is used |
|---|---|
| Logistic Regression | Simple and fast, works well on high-dimensional text data, and its coefficients show which words push a prediction towards fake or real |
| Decision Tree | Easy-to-understand baseline, but tends to memorise the training data |
| Random Forest | Many decision trees averaged together, which reduces overfitting compared to a single tree |
 
## Results
 
Evaluated on the test set (9,643 articles):
 
| Model | Train accuracy | Test accuracy | Macro F1 |
|---|---|---|---|
| Logistic Regression | 98.75% | 97.87% | 0.98 |
| Random Forest | 100% | 96.62% | 0.97 |
| Decision Tree | 100% | 91.76% | 0.92 |
 
- Logistic Regression is the best model, with only a small gap between train and test accuracy.
- The Decision Tree overfits: it scores 100% on the training data but only 91.8% on unseen data.
- Before cleaning the data, the Decision Tree appeared to reach about 99.5% accuracy. The drop after removing duplicates and source tags shows how much leakage was inflating the earlier numbers.
 
### Words the Model Relies On
 
Top words from the Logistic Regression coefficients:
 
- **Towards fake:** just, like, gop, obama, trump, america, video, watch, fact, know
- **Towards real:** said, told, spokesman, reporters, minister, presidential, and weekday names (monday, tuesday, ...)
 
The real-news words look like the style of a news agency (quoting officials and giving days of the week), while the fake-news words look like informal, opinion-style writing.
 
## Limitations
 
- The model learns writing style as much as truth. All real articles in this dataset come from a single news agency, so "sounds like a news-agency report" is an easy signal for the model.
- It may not work well on other sources. In a small hand-written test of 6 examples, a true article written in a casual tone was labelled fake, and a false article written in a news-agency tone was labelled real.
- Some top words reflect formatting, not meaning. For example, contractions such as "didn" and "dont" show up for different classes, which points to formatting differences between the sources.
- The dataset is mostly US politics from 2016 to 2017, so it may not generalise to other topics or years.
- Accuracy on one dataset is not proof that the model can detect fake news in general.
 
### Future Work
 
- Train and test on articles from several different sources
- Add cross-validation to check that the results do not depend on one particular split
- Try transformer-based models
- Build a small web app where a user can paste an article and see the prediction
 
## How to Run
 
1. Download the dataset from the Kaggle link above.
2. Place the files where the notebook expects them (or change the paths in the first cell):
   - `dataset/fake.csv/fake.csv`
   - `dataset/true.csv/true.csv`
3. Open `fake_news_detection.ipynb` in Google Colab or Jupyter Notebook.
4. Run all the cells in order.
 
Requirements: Python 3, pandas, numpy, scikit-learn
 
## Repository Structure
 
```
fake-news-detection/
|-- fake_news_detection(1).ipynb
|-- fake_news_detection(1).py
|-- README.md
```
 
## Tech Stack
 
Python, Pandas, NumPy, Scikit-learn (TF-IDF, Logistic Regression, Decision Tree, Random Forest)
 
## Author
 
Divya
 
