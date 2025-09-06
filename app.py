import streamlit as st
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# Load model and tokenizer
@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2-0.5B")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2-0.5B")
    return tokenizer, model

tokenizer, model = load_model()

def score_review_zero_shot(review):
    """Zero-shot classification for movie reviews"""
    prompt = f"""Question: Is the following review positive or negative about the movie?
    Review: {review} Answer:"""

    input_ids = tokenizer(prompt, return_tensors="pt").input_ids
    final_logits = model(input_ids).logits[0, -1]

    if final_logits[6785] > final_logits[8225]:
        return "Positive"
    else:
        return "Negative"

def score_review_few_shot(review):
    """Few-shot classification for movie reviews"""
    prompt = f"""\
    Analyze if the movie review is positive or negative. Note that complex themes or dark subject matter can still be positive reviews if the overall appreciation is positive:

    Review: This movie was absolutely terrible! The worst film I've ever seen.
    Sentiment: Negative

    Review: I loved every minute of it! The acting was superb and the story was engaging.
    Sentiment: Positive

    Review: While it had some good moments, overall it was quite disappointing.
    Sentiment: Negative

    Review: The special effects were amazing and the plot kept me on the edge of my seat!
    Sentiment: Positive

    Review: A complex yet a wonderful film about the depravity of man. It masterfully explores dark themes.
    Sentiment: Positive

    Review: A dark and thought-provoking masterpiece that challenges the audience.
    Sentiment: Positive

    Review: {review}
    Sentiment: """

    inputs = tokenizer(prompt, return_tensors="pt").input_ids
    outputs = model.generate(
        inputs,
        max_new_tokens=5,
        num_beams=5,  # Increased beam search
        temperature=0.3,  # Reduced temperature for more focused responses
        pad_token_id=tokenizer.eos_token_id,
        no_repeat_ngram_size=2  # Prevent repetition
    )
    
    result = tokenizer.decode(outputs[0]).split("Sentiment: ")[-1].strip()
    return result

def translate_to_spanish(english_text):
    """Translate English text to Spanish using few-shot learning"""
    prompt = f"""\
    Translate English to Spanish:
    
    English: I do not speak Spanish.
    Spanish: No hablo español.
    
    English: See you later!
    Spanish: ¡Hasta luego!
    
    English: Where is a good restaurant?
    Spanish: ¿Dónde hay un buen restaurante?
    
    English: What rooms do you have available?
    Spanish: ¿Qué habitaciones tiene disponibles?

    English: {english_text}
    Spanish: """

    inputs = tokenizer(prompt, return_tensors="pt").input_ids
    outputs = model.generate(
        inputs,
        max_new_tokens=30,
        num_beams=5,
        temperature=0.7
    )
    
    full_response = tokenizer.decode(outputs[0])
    translation = full_response.split("Spanish: ")[-1].strip()
    
    return translation

# Streamlit UI
st.title("🎬 Movie Review Analyzer & Translator")

# Create tabs for different functionalities
tab1, tab2, tab3 = st.tabs(["Zero-Shot Review Analysis", "Few-Shot Review Analysis", "English to Spanish Translation"])

with tab1:
    st.header("Zero-Shot Movie Review Analysis")
    st.write("Enter a movie review to analyze its sentiment using zero-shot classification.")
    
    review_text_zero = st.text_area("Enter your movie review:", height=100, key="zero_shot")
    
    if st.button("Analyze with Zero-Shot"):
        if review_text_zero:
            with st.spinner("Analyzing..."):
                sentiment = score_review_zero_shot(review_text_zero)
                st.write(f"### Sentiment: {sentiment}")
                
                # Add emoji based on sentiment
                if sentiment == "Positive":
                    st.write("😊 This is a positive review!")
                else:
                    st.write("😔 This is a negative review!")
        else:
            st.warning("Please enter a review first.")

with tab2:
    st.header("Few-Shot Movie Review Analysis")
    st.write("Enter a movie review to analyze its sentiment using few-shot classification with examples.")
    
    # Show example reviews
    with st.expander("See example reviews used for few-shot learning"):
        st.markdown("""
        - **Negative**: "This movie was absolutely terrible! The worst film I've ever seen."
        - **Positive**: "I loved every minute of it! The acting was superb and the story was engaging."
        - **Negative**: "While it had some good moments, overall it was quite disappointing."
        - **Positive**: "The special effects were amazing and the plot kept me on the edge of my seat!"
        - **Positive**: "A complex yet a wonderful film about the depravity of man. It masterfully explores dark themes."
        - **Positive**: "A dark and thought-provoking masterpiece that challenges the audience."
        """)
    
    review_text_few = st.text_area("Enter your movie review:", height=100, key="few_shot")
    
    if st.button("Analyze with Few-Shot"):
        if review_text_few:
            with st.spinner("Analyzing..."):
                sentiment = score_review_few_shot(review_text_few)
                st.write(f"### Sentiment: {sentiment}")
                
                # Add emoji based on sentiment
                if "Positive" in sentiment:
                    st.write("😊 This is a positive review!")
                else:
                    st.write("😔 This is a negative review!")
        else:
            st.warning("Please enter a review first.")

with tab2:
    st.header("English to Spanish Translation")
    st.write("Enter an English phrase to translate it to Spanish using few-shot learning.")
    
    english_text = st.text_area("Enter English text:", height=100)
    
    if st.button("Translate"):
        if english_text:
            with st.spinner("Translating..."):
                translation = translate_to_spanish(english_text)
                st.write("### Translation:")
                st.write(f"🇬🇧 English: {english_text}")
                st.write(f"🇪🇸 Spanish: {translation}")
        else:
            st.warning("Please enter some text to translate.")
