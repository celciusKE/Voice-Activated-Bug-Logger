import json
import whisper
import jiwer

model = whisper.load_model("small")
def run_test(audio_file,expected_text):
    result = model.transcribe(audio_file)
    output =result["text"].strip()
    wer = jiwer.wer(expected_text,output)
    return{
           'file':audio_file, 
           'expected':expected_text,
           'output':output,
           'wer':wer
           }
                    
#Load test cases
