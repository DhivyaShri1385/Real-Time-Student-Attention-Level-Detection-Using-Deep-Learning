🎓 EduVision Project Execution Guide
Phase 1: Environment Preparation

Before running the AI, you must ensure your Python environment is clean and has the correct libraries.

    Open Terminal in VS Code (Ctrl + `)

    Create a Virtual Environment:
    Bash

    python -m venv env

    Activate the Environment:

        Windows: .\env\Scripts\activate

        Mac/Linux: source env/bin/activate

Phase 2: Installing Dependencies

Using the requirements.txt file we created, install all necessary AI frameworks in one go.
Bash

pip install -r requirements.txt(if needed)

    Note: This installs TensorFlow for the LSTM logic and OpenCV for the real-time camera processing.

Phase 3: File Structure Verification

Ensure your folder looks exactly like this. The main.py relies on model_builder.py to function.
Plaintext


Phase 4: Running the System

Execute the main script. The system will initialize the CNN-LSTM layers and open your webcam.
Bash

python python.py

What to expect on screen:

    Terminal: You will see [INFO] Initializing Deep Learning Layers...

    Window: A camera feed will open.

    Analysis: Once a face is detected, a box will appear. After 10 frames (approx. 0.5 seconds), the Attention Status (ATTENTIVE / DISTRACTED / DROWSY) will appear above the head.

Phase 5: Proper Shutdown

To prevent your camera from "hanging" or crashing VS Code:

    Do NOT click the "X" on the window.

    Press 'q' on your keyboard while the camera window is active. This triggers the safety cleanup code.

