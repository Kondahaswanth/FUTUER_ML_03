import re
import spacy
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from spacy.matcher import PhraseMatcher

# 1. INITIALIZATION & SETUP
# Load spaCy model for NLP tasks
try:
    nlp = spacy.load("en_core_web_sm")
except:
    import os
    os.system("python -m spacy download en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

class ResumeScreener:
    def __init__(self, job_description, required_skills):
        self.job_description = job_description
        self.required_skills = [skill.lower() for skill in required_skills]
        self.matcher = PhraseMatcher(nlp.vocab)
        
        # Add required skills to the spaCy PhraseMatcher
        patterns = [nlp.make_doc(text) for text in required_skills]
        self.matcher.add("SKILLS", patterns)

    def clean_text(self, text):
        """Removes URLs, hashtags, mentions, and special characters."""
        text = text.lower()
        text = re.sub(r'http\S+\s*', ' ', text)  # remove URLs
        text = re.sub(r'RT|cc', ' ', text)       # remove RT and cc
        text = re.sub(r'#\S+', '', text)         # remove hashtags
        text = re.sub(r'@\S+', '  ', text)       # remove mentions
        text = re.sub(r'[%s]' % re.escape("""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~"""), ' ', text)  # remove punctuations
        text = re.sub(r'\s+', ' ', text)         # remove extra whitespace
        return text.strip()

    def extract_skills(self, text):
        """Identifies skills from the text using PhraseMatcher."""
        doc = nlp(text)
        matches = self.matcher(doc)
        found_skills = set()
        for match_id, start, end in matches:
            found_skills.add(doc[start:end].text.lower())
        return list(found_skills)

    def calculate_similarity(self, resume_text):
        """Calculates Cosine Similarity between Job Description and Resume."""
        documents = [self.clean_text(self.job_description), self.clean_text(resume_text)]
        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(documents)
        return cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]

    def screen_resume(self, resume_text, candidate_name="Candidate"):
        """Analyzes a single resume and provides a comprehensive report."""
        cleaned_resume = self.clean_text(resume_text)
        
        # 1. Similarity Score
        score = self.calculate_similarity(resume_text)
        
        # 2. Skill Extraction
        detected_skills = self.extract_skills(cleaned_resume)
        
        # 3. Gap Analysis
        missing_skills = [s for s in self.required_skills if s not in detected_skills]
        
        return {
            "Candidate": candidate_name,
            "Match Score": round(score * 100, 2),
            "Skills Found": detected_skills,
            "Missing Skills": missing_skills,
            "Status": "Shortlisted" if score > 0.4 else "Review Needed"
        }

# 2. SIMULATED DATASET
# In a real scenario, you would load this from a CSV or PDF files.
sample_resumes = [
    {
        "name": "Alice Johnson",
        "text": "Data Scientist with 5 years experience in Python, Machine Learning, and SQL. Expert in Scikit-learn and deep learning."
    },
    {
        "name": "Bob Smith",
        "text": "Java Developer skilled in Spring Boot, MySQL, and AWS. Basic knowledge of Python for scripting."
    },
    {
        "name": "Charlie Davis",
        "text": "NLP Engineer. Strong background in Python, spaCy, NLTK, and Transformers. Specialized in text mining."
    }
]

job_desc = """
We are looking for a Data Scientist or NLP Engineer proficient in Python. 
The ideal candidate should have experience with Machine Learning, spaCy, and SQL. 
Knowledge of NLTK and Scikit-learn is a plus.
"""
required_skills_list = ["Python", "Machine Learning", "SQL", "spaCy", "NLTK", "Scikit-learn"]

# 3. EXECUTION
screener = ResumeScreener(job_desc, required_skills_list)

results = []
print("-" * 50)
print("RESUME SCREENING SYSTEM REPORT")
print("-" * 50)

for candidate in sample_resumes:
    report = screener.screen_resume(candidate["text"], candidate["name"])
    results.append(report)

# Convert to DataFrame for clear ranking
df_results = pd.DataFrame(results).sort_values(by="Match Score", ascending=False)

# Display Results
for index, row in df_results.iterrows():
    print(f"Candidate: {row['Candidate']}")
    print(f"Match Score: {row['Match Score']}%")
    print(f"Status: {row['Status']}")
    print(f"Missing Skills: {', '.join(row['Missing Skills']) if row['Missing Skills'] else 'None'}")
    print("-" * 30)

# Save results for recruiter
df_results.to_csv("screened_candidates.csv", index=False)
print("\nResults exported to 'screened_candidates.csv'")
