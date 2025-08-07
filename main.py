import streamlit as st
import pickle

st.set_page_config(page_title="Mental Health Analysis", page_icon="🧠")
st.title("🧠 Mental Health Analysis App")
st.write("Enter a sentence describing how you feel. We'll analyze your mental state and suggest helpful tips and videos.")

# Load model and vectorizer
with open("D:\\mental_health_analysis\\model.pkl", "rb") as f:
    model = pickle.load(f)
with open("D:\\mental_health_analysis\\vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

user_input = st.text_area("How are you feeling today?", "")

# Suggestions and YouTube videos for each mood
mood_resources = {
    "Happy": {
        "suggestions": [
            "Keep nurturing your positive mindset!",
            "Spend time with loved ones to maintain your happiness.",
            "Engage in hobbies and activities that make you smile."
        ],
        "videos": [
            ("Mood Booster Best Songs", "https://www.youtube.com/watch?v=UPkMkIOzej8"),
            ("Dance Workout – Stay Fit & Energized", "https://www.youtube.com/watch?v=6L-9XNmuV6k"),
        ],
    },
    "Stressed": {
        "suggestions": [
            "Try some deep breathing exercises or meditation.",
            "Take short breaks during work to relax your mind.",
            "Practice yoga or light physical activity to relieve tension."
        ],
        "videos": [
            ("5-Minute Meditation to De-Stress", "https://www.youtube.com/watch?v=jHBtXsKt7xs"),
            ("Yoga for Stress Relief", "https://www.youtube.com/watch?v=4pLUleLdwY4"),
        ],
    },
    "Anxious": {
        "suggestions": [
            "Focus on grounding techniques like feeling your feet on the floor.",
            "Limit caffeine and stay hydrated.",
            "Try guided meditations or calming music."
        ],
        "videos": [
            ("Guided Meditation for Anxiety", "https://www.youtube.com/watch?v=MIr3RsUWrdo"),
            ("ASMR Relaxing Sounds", "https://www.youtube.com/watch?v=Zi4kcG3hG3k"),
        ],
    },
    "Depressed": {
        "suggestions": [
            "Reach out to friends, family, or a mental health professional.",
            "Try to get outside and enjoy some natural sunlight.",
            "Practice small self-care activities like journaling or light exercise."
        ],
        "videos": [
            ("Positive Affirmations", "https://www.youtube.com/watch?v=9QaN_Wy5VBI"),
            ("Simple Habits to Boost Your Mood", "https://www.youtube.com/watch?v=Ido0lHOFQEY"),
        ],
    },
    "Neutral": {
        "suggestions": [
            "Take some time to reflect on your goals and feelings.",
            "Try listening to relaxing music or watch something uplifting.",
            "Keep balanced activities and maintain social connections."
        ],
        "videos": [
            ("Lofi Beats to Chill & Study", "https://www.youtube.com/watch?v=jfKfPfyJRdk"),
            ("Cute Animal Compilation", "https://www.youtube.com/watch?v=tntOCGkgt98"),
        ],
    },
}

if st.button("Analyze"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        X = vectorizer.transform([user_input])
        prediction = model.predict(X)[0]
        st.success(f"🩺 Based on your input, your mental state seems to be: **{prediction}**")

        resources = mood_resources.get(prediction)
        if resources:
            st.markdown("### 💡 Suggestions for you:")
            for suggestion in resources["suggestions"]:
                st.markdown(f"- {suggestion}")

            st.markdown("### 🎬 Recommended YouTube Videos:")
            for title, url in resources["videos"]:
                st.markdown(f"- [{title}]({url})")
        else:
            st.info("No specific suggestions available for this mood.")
