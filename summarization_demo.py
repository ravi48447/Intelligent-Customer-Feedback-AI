from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import textwrap

model_name = "t5-small"  # upgrade to t5-base or bart-large-cnn for ROUGE benchmarks

print("Loading T5 model...")
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
print("Model loaded.")

def summarize(text: str, max_len=60, min_len=15):
    input_ids = tokenizer(
        "summarize: " + text, return_tensors="pt", truncation=True, max_length=512
    ).input_ids
    outputs = model.generate(
        input_ids,
        num_beams=4,
        length_penalty=1.0,
        max_length=max_len,
        min_length=min_len,
        early_stopping=True,
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

if __name__ == "__main__":
    long_feedback = (
        "I have been using your product for three months. While I appreciate the quick response time from support, "
        "the most recent update introduced several bugs. The app crashes when I try to export reports, the dashboard "
        "charts are slow to load, and I still do not see the filter options that were promised. Overall, I like the "
        "direction, but these issues are impacting my work and I need them addressed urgently."
    )

    short_summary   = summarize(long_feedback, max_len=40, min_len=10)
    detailed_summary= summarize(long_feedback, max_len=100, min_len=40)

    print("\nOriginal:\n", textwrap.fill(long_feedback, 100))
    print("\n--- Short Summary ---\n", short_summary)
    print("\n--- Detailed Summary ---\n", detailed_summary)
