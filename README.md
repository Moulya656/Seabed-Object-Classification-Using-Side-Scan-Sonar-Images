## How to Use This Project

### 1. Clone the Repository

```bash
git clone https://github.com/Moulya656/Seabed-Object-Classification-Using-Side-Scan-Sonar-Images.git
```

### 2. Navigate to the Project Directory

```bash
cd Seabed-Object-Classification-Using-Side-Scan-Sonar-Images
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the virtual environment (Windows PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install Required Dependencies

```bash
pip install -r requirements.txt
```

### 5. Set Up the Trained Models

Obtain the required YOLOv8, ResNet18 and EfficientNet-B0
trained model weights and place them in their respective
directories as specified in the source code.

### 6. Run the Flask Application

```bash
python app.py
```

### 7. Open the Application

Open your web browser and navigate to:

http://127.0.0.1:5000/

### 8. Use the Application

- Upload a Side-Scan Sonar image.
- Perform object detection or classification.
- View the detected seabed objects.
- View the predicted class (Aircraft or Ship).
- Check the prediction confidence score.
- View the Grad-CAM visualization to understand
  the model's prediction.

### Note

The trained model weights and datasets are not included
in this repository. The required model weights must be
obtained separately before running the application.