# Sentiment analysis with text, speech and images

This Tkinter prototype exposes three input paths. Typed text and transcribed speech share a Keras text classifier. Uploaded images use a separate classifier. All three paths display a binary positive or negative label.

| Input | Processing |
| --- | --- |
| Text | The saved tokenizer converts the sentence into a sequence, which is padded before text inference. |
| Microphone | SpeechRecognition sends audio to its Google recognition backend. The text model then scores the transcript. |
| Image | Pillow resizes the image to 256 × 256 pixels. The application scales the pixel values before running the image model. |

The [desktop application](app.py) contains the three input handlers. The [text training notebook](TextClasification.ipynb) documents the recurrent classifier, and the repository includes the [tokenizer](tokenizer.pickle), [text model](sentiment_analysis_model.h5) and [image model](happysadmodel.h5).

**Startup dependency.** The application also loads `model1.h5` before opening the desktop window. That file is absent from this checkout, and the resulting `loaded_image_model` variable is unused by the image handler. This extra load must be resolved to run the interface from a fresh checkout.

## License

This project is licensed under the MIT License.
