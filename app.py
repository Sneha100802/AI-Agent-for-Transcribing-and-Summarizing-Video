import streamlit as st
from main import video_to_summary
import os

def main():
    st.title("Video Summarizer")
    st.write("Upload a video file to get a summarized transcription.")
    # File uploader widget
    uploaded_file = st.file_uploader("Choose a video file", type=["mp4", "mov", "avi", "mkv"])

    if uploaded_file is not None:
        # Save the uploaded file to a temporary location
        with open("uploaded_video.mp4", "wb") as f:
            f.write(uploaded_file.read())

        st.write("Transcribing and summarizing the video. This may take a few moments...")

        # Run the pipeline
        summary_result = video_to_summary(
            video_path="uploaded_video.mp4",
            model_size="base",
            summarization_model_name="facebook/bart-large-cnn",
            max_chunk_size=2000,
            use_chunking=True
        )

        # Display the summary result
        st.subheader("Summary:")
        st.text_area("Video Summary", summary_result, height=300)

        # Optionally, remove the uploaded video after processing
        if os.path.exists("uploaded_video.mp4"):
            os.remove("uploaded_video.mp4")

if __name__ == "__main__":
    main()