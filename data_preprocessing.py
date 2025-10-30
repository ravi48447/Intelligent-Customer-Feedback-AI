import os, random, re
import pandas as pd
from sklearn.utils import shuffle
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

os.makedirs("data", exist_ok=True)

print("\n🔹 Checking and downloading required NLTK data...")
nltk.download('punkt', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('stopwords', quiet=True)
print("✅ NLTK data ready.\n")

random.seed(42)

CUSTOMER_NAMES = ["Alex", "Sam", "Priya", "Divya", "Jordan", "Taylor", "Morgan", "Riley", "Robin", "Dana", "Amit", "Sonia", "Brian", "Leah", "Vikas", "Emily", "Raj", "Lee", "Naomi", "Luis"]
AGENT_NAMES = ["Joey", "Kim", "Chris", "Pat", "Jamie", "Harsh", "Saanvi", "Elena", "Mike", "Tim", "Preeti"]
PRODUCTS = ["mobile app", "website", "subscription", "laptop", "payment portal", "support", "feature", "order", "account", "dashboard", "delivery", "customer service", "return process", "refund system", "update", "newsletter", "help desk"]
PLATFORMS = ["email", "chat", "phone", "Facebook", "Twitter", "Instagram", "WhatsApp", "web form", "survey", "app store review", "support ticket"]

POS_TEMPLATE = [
    "{greet}! I just wanted to say {adj}. The {product} is {compliment} {ending}",
    "{greet} {agent}, thanks for your {help_desc}! {compliment} experience with {product} via {platform}.",
    "Hey! {compliment}. The {product} worked {adj2} for me.",
    "I was so {feeling} to use the {product}. Please thank {agent} as well!",
    "The {product} team at {platform} is {adj}!"
]
NEG_TEMPLATE = [
    "{greet}! I'm facing {problem} on the {product}. It's very {bad_adj}. Please assist.",
    "Disappointing experience with {product} on {platform}. Still no response from {agent}.",
    "My {product} broke after {rand_days} days. Support has been {bad_adj}. {problem}",
    "Sorry but I'm really {neg_feeling} about your {product}. {problem} Still waiting for a fix.",
    "Why does {product} keep showing errors? {platform} support is {bad_adj}."
]
NEU_TEMPLATE = [
    "Received the {product} as described. It's pretty {neutral_adj}.",
    "Nothing great, nothing bad: {product} is okay so far.",
    "It's a {neutral_adj2} experience using {product}, met my basic needs.",
    "My interaction via {platform} was {neutral_adj}.", 
    "I guess the {product} does the job."
]

ALL_TEMPLATES = [(POS_TEMPLATE, "Positive"), (NEG_TEMPLATE, "Negative"), (NEU_TEMPLATE, "Neutral")]

GREETINGS = ["Hi", "Hello", "Hey", "Greetings", "Dear team", "Good day", "To whom it may concern"]
COMPLIMENTS = ["fantastic", "wonderful", "amazing", "excellent", "brilliant", "impressive", "top-notch"]
HELP_DESCS = ["prompt help", "quick support", "detailed response", "amazing customer care", "professionalism", "timely updates", "friendly answers"]
POS_ADJ = ["smooth", "seamless", "helpful", "great", "outstanding", "reliable", "easy"]
POS_FEELINGS = ["happy", "delighted", "satisfied", "pleased", "relieved", "excited", "grateful"]
POS_ENDING = ["Thanks a lot!", "Much appreciated.", "Keep it up!", "Cheers.", "Will recommend.", "10/10.", "🙌"]
POS_ADJ2 = ["perfectly", "flawlessly", "effortlessly", "nicely", "well"]

PROBLEMS = ["login failed", "order delayed", "payment error", "system crash", "data lost", "invoice not received", "settings not saved", "can't download file", "crashes on start", "password reset fails", "can't contact support", "refund not processed"]
BAD_ADJ = ["slow", "unresponsive", "rude", "unhelpful", "complicated", "confusing", "unreliable", "late"]
NEG_FEELINGS = ["frustrated", "unhappy", "disappointed", "irritated", "angry", "annoyed", "upset" ]
RAND_DAYS = list(map(str, range(2,21)))

NEUTRAL_ADJ = ["fine", "average", "okay", "standard", "typical", "neutral", "alright"]
NEUTRAL_ADJ2 = ["mild", "fair", "calm", "basic", "unremarkable"]

records = []
for tpls, sentiment in ALL_TEMPLATES:
    for _ in range(1300):      # 1300 x 3 = 3900 raw rows
        if sentiment == "Positive":
            text = random.choice(tpls).format(
                greet=random.choice(GREETINGS),
                adj=random.choice(POS_ADJ),
                product=random.choice(PRODUCTS),
                compliment=random.choice(COMPLIMENTS),
                agent=random.choice(AGENT_NAMES),
                help_desc=random.choice(HELP_DESCS),
                adj2=random.choice(POS_ADJ2),
                ending=random.choice(POS_ENDING),
                feeling=random.choice(POS_FEELINGS),
                platform=random.choice(PLATFORMS)
            )
        elif sentiment == "Negative":
            text = random.choice(tpls).format(
                greet=random.choice(GREETINGS),
                problem=random.choice(PROBLEMS),
                product=random.choice(PRODUCTS),
                bad_adj=random.choice(BAD_ADJ),
                agent=random.choice(AGENT_NAMES),
                rand_days=random.choice(RAND_DAYS),
                neg_feeling=random.choice(NEG_FEELINGS),
                platform=random.choice(PLATFORMS)
            )
        else:
            text = random.choice(tpls).format(
                product=random.choice(PRODUCTS),
                neutral_adj=random.choice(NEUTRAL_ADJ),
                neutral_adj2=random.choice(NEUTRAL_ADJ2),
                platform=random.choice(PLATFORMS)
            )
        records.append((text, sentiment))

# Add mild noise
NOISE = [" 😞", "!", ".", "~", None, " ", ",", "*", "🙂", "?"]
def add_noise(text):
    if random.random() < 0.08:
        n = random.choice(NOISE)
        if n is None:
            return None
        return text + n
    return text
records = [(add_noise(r[0]), r[1]) for r in records if r[0] is not None]

df = pd.DataFrame(records, columns=["feedback", "sentiment"])
print(f"📊 Raw dataset created with {len(df)} rows.")

df = shuffle(df, random_state=42).reset_index(drop=True)
df.dropna(subset=["feedback"], inplace=True)

def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()
df["feedback_clean"] = df["feedback"].apply(clean_text)
before = len(df)
df.drop_duplicates(subset=["feedback_clean"], inplace=True)
after = len(df)
print(f"🧹 Dropped {before - after} duplicates. Rows now: {after}")

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()
def preprocess(text: str) -> str:
    tokens = nltk.word_tokenize(text)
    tokens = [t for t in tokens if t.isalpha() and t not in stop_words]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(tokens)

print("\n⚙️ Preprocessing text (tokenize → remove stopwords → lemmatize)...")
df["cleaned_feedback"] = df["feedback_clean"].apply(preprocess)
df = df[df["cleaned_feedback"].str.len() > 0].reset_index(drop=True)
print(f"✅ After preprocessing: {len(df)} clean rows remain.")
out_path = "data/cleaned_feedbacks.csv"
df[["cleaned_feedback", "sentiment"]].to_csv(out_path, index=False)
print(f"\n💾 Saved cleaned dataset → {out_path}")
print(df["sentiment"].value_counts())
