# SafeFall AI

### AI-Powered Elderly Fall Detection and Activity Recognition

**Author:** Dwij Vala  
**Email:** your-email@example.com

SafeFall AI is a computer vision and deep learning project built for the **IB Career-related Studies Artificial Intelligence FA-2**.

The goal is simple: use a camera feed or uploaded media to identify human activity, detect potentially dangerous falls, and present the results through an interactive Streamlit dashboard.

The project combines **MediaPipe Pose**, posture-based feature extraction, deep learning classification, temporal analysis, and an alert system. The application is designed as an educational project, but the underlying pipeline is structured with real-world use in mind.

---

## Why SafeFall AI?

Falls can be particularly dangerous for elderly people, especially when they are alone or when a caregiver cannot continuously monitor them.

A conventional camera system can record what is happening, but recording alone does not answer the important question:

> **Does someone need attention right now?**

SafeFall AI attempts to add that layer of intelligence.

Instead of relying only on the appearance of a person in an image, the system analyses their body position and movement. Pose estimation provides information about the person's shoulders, elbows, hips, knees, ankles and other body landmarks, which can then be used to understand posture and activity.

The system is intended as an **assistive monitoring tool**, not a replacement for healthcare professionals or emergency services.

---

## Project Objectives

SafeFall AI is designed to:

- Detect potential fall incidents.
- Recognise common human activities.
- Estimate human body pose using MediaPipe.
- Analyse images and videos.
- Provide activity predictions with confidence scores.
- Display pose visualisations.
- Generate a warning when a fall is detected.
- Provide monitoring analytics.
- Provide an interactive Streamlit interface.
- Evaluate the trained model using standard machine learning metrics.
- Provide a foundation that can be extended to real-time monitoring.

The target activity categories are:

| Class | Description |
|---|---|
| **Fall Detected** | A potentially dangerous fall or post-fall state |
| **Walking** | Upright movement |
| **Sitting** | Seated posture |
| **Standing** | Upright stationary posture |
| **Normal Activity** | Other non-fall movement or posture |

---

## How It Works

At a high level, SafeFall AI follows this pipeline:

```text
                 INPUT
       Image / Video / Camera
                    │
                    ▼
            MediaPipe Pose
                    │
                    ▼
             Body Landmarks
                    │
                    ▼
          Feature Extraction
                    │
             ┌──────┴──────┐
             │             │
             ▼             ▼
        Pose Features   Geometry / Posture
             │             │
             └──────┬──────┘
                    ▼
             Activity Model
                    │
                    ▼
          Activity Prediction
                    │
             ┌──────┴──────┐
             │             │
          Fall?          Other
             │             │
             ▼             ▼
       Alert Logic      Activity Result
             │             │
             └──────┬──────┘
                    ▼
            Streamlit Dashboard
```

For video input, the system can use predictions across multiple frames rather than treating every frame as an isolated decision. This helps reduce the chance of declaring a fall because of one unusual frame.

---

## Computer Vision: MediaPipe Pose

SafeFall AI uses **MediaPipe Pose** for human pose estimation.

MediaPipe identifies body landmarks representing important points such as:

- Nose
- Shoulders
- Elbows
- Wrists
- Hips
- Knees
- Ankles
- Feet

Each detected landmark provides spatial information that can be used to describe the person's posture.

This is useful for fall detection because a fall changes the relationship between major body parts.

For example, the difference between an upright person and someone lying on the ground can be reflected in:

- Body orientation
- Hip position
- Shoulder position
- Vertical body extent
- Horizontal body extent
- Joint angles
- Relative distances between landmarks

Using pose information also makes the system less dependent on the visual appearance of a particular room.

---

## Feature Engineering

The project does not simply feed raw camera frames into a classifier.

Pose information is transformed into features that describe the person's body configuration.

The feature representation can include:

- Landmark coordinates
- Landmark visibility
- Body orientation
- Joint angles
- Relative body dimensions
- Hip and shoulder positions
- Leg configuration
- Body aspect ratio
- Distances between important joints
- Other posture-related measurements

The purpose is to make the model focus on **human posture and movement** rather than simply learning the appearance of a particular background.

For a fall-detection system, this distinction matters. A person falling in a bedroom should still be recognised as a fall even if the model has mostly seen falls in a different environment.

---

## Deep Learning Models

The project explores deep learning approaches for activity classification.

The main approach uses a **Convolutional Neural Network (CNN)**, with temporal modelling through a **CNN + LSTM** approach.

### CNN

The CNN learns patterns within the extracted human-pose representation.

Instead of learning directly from every pixel in the image, the model works with information that describes the human body and posture.

This helps reduce the amount of irrelevant visual information the model needs to process.

### CNN + LSTM

A fall is not always defined by one particular body position.

The movement leading to that position can be just as important.

For this reason, the temporal model processes sequences of frames. The CNN extracts useful features while the LSTM captures information across time.

Conceptually:

```text
Frame 1 ─┐
Frame 2 ─┤
Frame 3 ─┤
Frame 4 ─┤──► CNN Features ─► LSTM ─► Activity
Frame 5 ─┤
Frame 6 ─┘
```

This allows the system to consider how a person's posture changes instead of looking at every frame in isolation.

---

## Fall Detection Logic

SafeFall AI does not need to treat every high-confidence fall prediction as an immediate emergency.

For video analysis, predictions can be examined across consecutive frames.

The basic idea is:

```text
Fall Probability
       │
       ▼
Confidence Check
       │
       ▼
Temporal Confirmation
       │
       ▼
Potential Fall
       │
       ▼
Warning / Alert
```

This approach helps reduce false alarms caused by:

- Temporary pose-estimation errors
- Unusual but harmless poses
- Single-frame classification errors
- Brief changes in body orientation

The alert generated by the application is a monitoring warning. The system does not claim to automatically contact emergency services.

---

## Dataset

The project uses the **IMVIA Fall Detection Dataset**.

The dataset contains videos recorded in multiple environments, including:

```text
Home_01
Home_02
Coffee_room_01
Coffee_room_02
Lecture_room
Office
```

One challenge encountered during development was that the dataset does not have one perfectly uniform folder and annotation structure.

Because of this, the preprocessing pipeline was designed to discover videos and annotation files dynamically instead of relying on one hard-coded directory structure.

The dataset discovery stage identified:

```text
190 videos
130 resolved video/annotation relationships
60 unresolved videos
```

The annotation files also contain different forms of information. Some include explicit fall start and end frames, while other annotation files contain frame-level records without a fall interval.

The project therefore treats:

1. Dataset discovery
2. Annotation matching
3. Annotation parsing
4. Feature extraction
5. Model preparation

as separate stages.

This makes the data pipeline easier to debug and extend.

---

## Dataset Splitting

The project uses a **video-level split** rather than randomly splitting individual frames.

The target split is:

```text
70% Training
15% Validation
15% Testing
```

This is important for video-based machine learning.

If individual frames from the same video were randomly distributed between training and testing, neighbouring frames could appear in both sets. Since consecutive video frames can look extremely similar, this could produce an unrealistically high test score.

Keeping complete videos within a single split gives a more meaningful estimate of how the model performs on unseen recordings.

---

## Model Evaluation

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

Additional analysis can include:

- Per-class performance
- Prediction confidence
- ROC analysis
- Precision-recall analysis
- Misclassified examples
- Training and validation curves
- Fall-specific performance

The confusion matrix is particularly useful because overall accuracy does not explain which activities are being confused.

For example:

```text
Walking ↔ Standing
```

may be difficult because both activities can produce similar body configurations in a single frame.

Similarly:

```text
Normal Activity ↔ Fall
```

is important to investigate because a false fall alert can reduce the usefulness of a monitoring system.

---

## Streamlit Application

The final user-facing application is built using **Streamlit**.

The dashboard is designed so that someone can interact with the AI system without needing to work directly with the underlying Python scripts.

### Image Analysis

Users can provide an image and receive:

- Pose estimation
- Activity prediction
- Confidence information
- Fall status
- Visual pose output

### Video Analysis

Users can upload a video and analyse activity across its frames.

The system can display:

- Frame-level predictions
- Activity results
- Fall probability
- Confirmed fall events
- Relevant visual information

### Prediction

The application can display:

- Predicted activity
- Confidence
- Fall status
- Pose information

### Alerts

When the system confirms a potential fall, the dashboard displays a warning.

### Monitoring Analytics

The dashboard can provide information such as:

- Total predictions
- Fall detections
- Activity distribution
- Confidence information
- Prediction history
- Detection timelines

---

## Project Structure

The project is organised into separate components instead of putting the entire application into one Python file.

```text
SafeFall AI/
│
├── app.py
├── config.py
├── requirements.txt
│
├── src/
│   └── safefall/
│       ├── data/
│       │   ├── contracts.py
│       │   ├── discovery.py
│       │   └── annotations.py
│       │
│       ├── pose/
│       │
│       ├── models/
│       │
│       ├── inference/
│       │
│       └── evaluation/
│
├── models/
│
├── data/
│
├── outputs/
│
├── notebooks/
│
├── tests/
│
└── docs/
```

The project is organised so that data processing, pose estimation, model training, inference, evaluation and application code remain separate.

This makes the project easier to maintain, test and extend.

---

## Running the Project Locally

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd SafeFall-AI
```

### 2. Create a virtual environment

#### Windows

```powershell
python -m venv .venv
.venv\Scripts\activate
```

#### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the dataset

The raw IMVIA dataset is not included in the GitHub repository because of its size.

Place the dataset in the location expected by the project configuration.

The expected structure is approximately:

```text
IMVIA Dataset/
├── Home_01/
├── Home_02/
├── Coffee_room_01/
├── Coffee_room_02/
├── Lecture_room/
└── Office/
```

### 5. Start the Streamlit application

```bash
streamlit run app.py
```

The application should then open in your browser.

---

## Training Pipeline

The project separates model training from application inference.

A typical workflow is:

```text
IMVIA Dataset
      │
      ▼
Dataset Discovery
      │
      ▼
Annotation Parsing
      │
      ▼
Pose Extraction
      │
      ▼
Feature Preparation
      │
      ▼
Train / Validation / Test Split
      │
      ▼
CNN Training
      │
      ▼
CNN + LSTM Training
      │
      ▼
Evaluation
      │
      ▼
Model Export
      │
      ▼
Streamlit Inference
```

Training can take considerably longer than normal application inference, so the trained model should be saved and reused rather than retraining every time the application starts.

---

## Deployment

The application is designed to be deployed through **Streamlit Cloud**.

The basic deployment architecture is:

```text
GitHub Repository
       │
       ▼
Streamlit Cloud
       │
       ├── Application
       ├── Trained Model
       ├── Inference Code
       └── Runtime Dependencies
               │
               ▼
        User Uploads Media
               │
               ▼
          AI Prediction
               │
               ▼
          Alert / Result
```

The raw dataset is not required for normal model inference once the trained model and required model artefacts are available.

### Live Application

**Streamlit:**  
[ADD YOUR STREAMLIT URL HERE]

---

## Limitations

SafeFall AI is a school research and development project, so there are several limitations that need to be considered.

### Dataset realism

Fall datasets commonly contain staged falls. Real elderly falls can be considerably less predictable.

People may fall:

- Against furniture
- Partially outside the camera frame
- Behind objects
- In unusual directions
- At different speeds
- With mobility aids

### Camera conditions

Performance can change with:

- Poor lighting
- Different camera angles
- Occlusion
- Furniture
- Multiple people
- Unusual clothing
- Low-quality video

### Similar postures

Some activities naturally look similar in a single frame.

For example, a person standing still and a person beginning to walk may have nearly identical body configurations at one point in time.

This is one reason temporal modelling is useful.

### Pose estimation

If important parts of the body are hidden, MediaPipe may not produce reliable landmarks.

A poor pose estimate can then affect the classifier.

### False alarms

An unusual posture can sometimes resemble a fall.

A practical system therefore needs a balance between:

```text
Missing a genuine fall
        versus
Triggering a false alarm
```

### Missed falls

No computer vision system should be assumed to detect every real-world fall.

For these reasons, SafeFall AI should be treated as an **assistive monitoring system**, not a certified medical device.

---

## Future Improvements

There are several directions in which SafeFall AI could be extended.

### More real-world data

Adding more footage from real elderly-care environments would provide a better test of generalisation.

### Stronger temporal modelling

A more advanced temporal architecture could learn detailed movement patterns across longer sequences.

Possible approaches include:

- LSTM
- GRU
- Temporal CNNs
- Transformers

### Improved fall confirmation

Additional information such as:

- Body velocity
- Acceleration
- Ground-contact estimation
- Person tracking
- Body orientation

could help distinguish genuine falls from unusual but harmless movement.

### Low-light support

Infrared or depth cameras could improve pose estimation when lighting conditions are poor.

### Multi-person monitoring

A future version could track multiple people simultaneously and identify which person requires attention.

### CCTV integration

The system could eventually be adapted to work with existing CCTV infrastructure rather than only uploaded media.

### Continuous learning

With appropriate data collection and validation, new activity examples could be incorporated into future versions of the model.

---

## Responsible AI

SafeFall AI deals with a sensitive application area: healthcare monitoring.

A useful system in this area has to consider more than model accuracy.

Important considerations include:

- Privacy
- Consent
- Secure handling of video
- Data retention
- False alarms
- Missed detections
- Human oversight
- Responsible deployment

The model's output should be treated as an **alert for human attention**, rather than an automatic medical judgement.

A real deployment would require appropriate testing, validation, privacy safeguards and human oversight before being used in a healthcare environment.

---

## FA-2 Evidence

The project is designed around the requirements of the IB Career-related Studies Artificial Intelligence FA-2.

The assessment requires the project to demonstrate areas including:

- Problem definition
- Dataset selection
- Data preprocessing
- Pose estimation
- Model development
- Model evaluation
- Fall/activity classification
- Alert generation
- Streamlit deployment
- Monitoring and maintenance

The project also produces supporting evidence such as:

- Pose estimation outputs
- Prediction examples
- Evaluation metrics
- Confusion matrix
- Training graphs
- Model comparison
- Streamlit dashboard
- Fall alert demonstration
- Deployment link

---

## References

The project uses the following technologies:

- **MediaPipe Pose** for human pose estimation
- **TensorFlow / Keras** for deep learning
- **OpenCV** for computer vision and video processing
- **NumPy** for numerical computation
- **Pandas** for data processing
- **Scikit-learn** for model evaluation
- **Streamlit** for the application interface and deployment

The project uses the **IMVIA Fall Detection Dataset** as its primary dataset.

---

## Author

### Dwij Vala

**IB Career-related Studies**  
**Artificial Intelligence**  
**Machine Learning & Deep Learning FA-2**

**Email:** your-email@example.com

---

## Disclaimer

SafeFall AI was developed as an educational AI project.

It is not a certified medical device and should not be used as the sole basis for healthcare or emergency decisions.

A real-world deployment would require substantially more testing, validation, privacy safeguards, safety testing and human oversight.
