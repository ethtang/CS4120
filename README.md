**Step 1** 
Before running code in repo it's suggested that you set up a virtual environment:
    python -m venv venv
    source venv/bin/activate *You should see (venv) before your username in the terminal*

**Step 2** 
This project requires multiple packages to be installed such as:
    PyTorch, NLTK, Pandas", numpy, scikit-learn

**Step 3**
Multiple files in our project use Google Colab. If you are using VSCode to run our project you may be prompted to install Colab or Jupyter extensions while attempting to run the .ipynb files. You may accept the installation prompt or install the required packages on your own.
    Extension Required: 
        Jupyter

**Step 4**
**It's important that you are within a virtual environment before running the install_script.py script as installing packages globally may disrupt your current OS setup.**     
If you do not have these packages already installed you may run: python install_script.py
This script will install the afformentioned packages.

**Step 5**
The cleaned book dataset and movie dataset with feature engineering must be downloaded at the following location:
https://drive.google.com/drive/folders/1X9Wvlu--fd-cp4xRxDvksyaZ0OyHcQ9o?usp=sharing

Files required:
    df_book_reviews_spoiler_features.csv
    df_movie_reviews_spoiler_features.csv
    book_X_tfidf.npz
    movie_X_tfidf.npz

**Step 6**
The cleaned dataset files should be placed in the "data" directory before attempting to run logistic_regression.ipynb or bilstm.py.

**Logistic Regression:**
Navigate to logistic_regression.ipynb file
Click "Run All" button at top of file
When prompted, select your virtual environment kernel

**Run BiLSTM**
While in directory: (venv) /home/<username>/CS4120
Run command: python bilstm.py
Observe terminal output

A single run with default hyperparameters will take over an hour depending on your system, it's recommended to use a smaller sample size to observe a complete run: python bilstm.py --num_samples 10000

For information about command line arguments run command: python bilstm.py --help

**Run RoBERTa**
Was unable to run RoBERTa on Mac, so it is trained on Google Cloud. You will need the gcloud CLI installed and a Google Cloud project with billing enabled.

To set up the gcloud CLI:
    Install it by following: https://cloud.google.com/sdk/docs/install
    Log in: gcloud auth login
    Select your project: gcloud config set project <project-id>
    Enable billing for the project at: https://console.cloud.google.com/billing
    Check everything is ready: ./roberta_train.sh preflight

The raw dataset files must be placed in the "data" directory:
    IMDB_reviews.json
    goodreads_reviews_spoiler.json.gz

While in directory: (venv) /home/<username>/CS4120
Run command: ./roberta_train.sh all full
Observe terminal output

A full run takes about 2 hours, it's recommended to do a quick test run first: ./roberta_train.sh all test

The trained model is saved to runs/full/final. The VM shuts itself down after training, to stop it manually run command: ./roberta_train.sh stop

To score the trained model on the test set run command: python predict_roberta.py full
