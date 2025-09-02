import os
from transcriber import extract_audio, transcribe_audio
from summarizer import summarize_text
from utils import chunked_summarize

def video_to_summary(
        video_path: str,
        model_size: str = "base",
        summarization_model_name: str = "facebook/bart-large-cnn",
        max_chunk_size: int = 2000,
        use_chunking: bool = False,
) -> str:
    
    # extract audio
    audio_path = "temp_audio.wav"
    extract_audio(video_path, audio_path)

    # Transcribe audio to text
    transcript = transcribe_audio(audio_path, model_size=model_size)

    # Summarize the transcribed text 
    if use_chunking:
        #summarize in multiple chunks and do a final summary
        final_summary = chunked_summarize(
        text=transcript,
        summarize_func=lambda text: summarize_text(
            text, model_name=summarization_model_name
        ),
        max_chunk_size=2000
    )
    else:
        #summarize in a single pass which works best for shorter transcripts
        final_summary = summarize_text(
            transcript,
            model_name=summarization_model_name
        )
    
    if os.path.exists(audio_path):
        os.remove(audio_path)

    return final_summary

if __name__ == "__main__":
    video_path = "example_video.mp4"  
    summary = video_to_summary(
        video_path,
        model_size="base",
        summarization_model_name="facebook/bart-large-cnn",
        max_chunk_size=2000,
        use_chunking=True
    )
    print("Final Summary:")
    print(summary)
    
   