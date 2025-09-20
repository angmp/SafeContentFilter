# text_preprocessing.py (update)
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
from wordsegment import load, segment

# Pastikan stopwords sudah di-download
nltk.download('punkt')
nltk.download('stopwords')

# Load model wordsegment
load()

# Fungsi untuk load slang CSV menjadi dictionary
def load_slang_dict(slang_file):
    slang_df = pd.read_csv(slang_file, encoding='latin1')
    return dict(zip(slang_df.iloc[:,0], slang_df.iloc[:,1]))

# Fungsi preprocessing utama
def preprocess_text(text, slang_dict=None, do_stemming=False):
    """
    text: string input
    slang_dict: dictionary typo -> formal
    do_stemming: True jika ingin stemming
    """
    # 1. Lowercase
    text = text.lower()
    
    # 2. Remove URLs & mentions
    text = re.sub(r'http\S+|www\S+|@\S+', '', text)
    
    # 3. Segment kata menempel
    words = []
    for token in text.split():
        words.extend(segment(token))
    text = ' '.join(words)
    
    # 4. Replace slang/typo
    if slang_dict:
        text = ' '.join([slang_dict.get(word, word) for word in text.split()])
    
    # 5. Remove special characters & numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # 6. Tokenization
    tokens = word_tokenize(text)
    
    # 7. Stopword removal
    stop_words = set(stopwords.words('indonesian'))  
    tokens = [word for word in tokens if word not in stop_words]
    
    # 8. Optional: Stemming
    if do_stemming:
        stemmer = PorterStemmer()
        tokens = [stemmer.stem(word) for word in tokens]
    
    return ' '.join(tokens)
