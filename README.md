# NutriGuide-Ai 🤖🥗

An intelligent Machine Learning-powered web application for personalized nutrition and health guidance.

## 🚀 Features

### 🔥 Calorie Prediction
- **Ensemble ML Model**: Combines Random Forest and Neural Network for accurate predictions
- **Personalized Estimates**: Based on age, gender, height, working type, and sleep patterns
- **Real-time Processing**: Instant results with comprehensive validation

### 🥗 Diet Recommendations
- **Smart Rule-based System**: Intelligent recommendations based on BMI, activity level, and goals
- **Multiple Diet Plans**: Mediterranean, Low-Carb, High-Protein, and more
- **Health-focused**: Considers age, weight goals, and lifestyle factors

## 🛠️ Technology Stack

- **Backend**: Python Flask
- **Machine Learning**: Scikit-learn, TensorFlow/Keras
- **Frontend**: HTML5, CSS3, Jinja2 Templates
- **Data Processing**: Pandas, NumPy
- **Model Serialization**: Joblib, Pickle

## 📊 ML Models

### Calorie Prediction Model
- **Type**: Ensemble Learning (Random Forest + ANN)
- **Features**: Age, Gender, Height, Working Type, Sleep Hours
- **Accuracy**: High precision with ensemble weighting
- **Training**: Kaggle environment with scikit-learn 1.2.2

### Diet Recommendation System
- **Type**: Rule-based Expert System
- **Logic**: BMI calculation, TDEE estimation, goal-based recommendations
- **Personalization**: Activity level, sleep quality, age considerations

## 🏃‍♂️ Quick Start

### Prerequisites
- Python 3.8+
- Git

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/AbdullahAziz01/NutriGuide-Ai.git
   cd NutriGuide-Ai
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   # Windows
   .\venv\Scripts\Activate.ps1
   # Linux/Mac
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download ML models**
   - Place `calorie_prediction_ensemble_pipeline.pkl` in the root directory
   - Place `diet_recommendation_pipeline.pkl` in the root directory

5. **Run the application**
   ```bash
   python app.py
   ```

6. **Open in browser**
   ```
   http://localhost:5000
   ```

## 📁 Project Structure

```
NutriGuide-Ai/
├── app.py                      # Main Flask application
├── model_loader.py             # ML model compatibility utilities
├── requirements.txt            # Python dependencies
├── .gitignore                 # Git ignore rules
├── static/                     # CSS, JS, images
│   └── style.css
├── templates/                  # HTML templates
│   ├── base.html
│   ├── home.html
│   ├── calorie.html
│   └── diet.html
└── venv/                       # Virtual environment (not in repo)
```

## 🔬 ML Pipeline

### Data Preprocessing
- Feature scaling with StandardScaler
- Categorical encoding with LabelEncoder
- Missing value handling

### Model Training
- **Random Forest**: Bootstrap aggregation with feature randomization
- **Neural Network**: Multi-layer perceptron with backpropagation
- **Ensemble**: Weighted averaging of predictions

### Model Compatibility
- Handles scikit-learn version differences
- Custom unpickling for TensorFlow/Keras models
- Fallback loading mechanisms

## 🎯 Usage Examples

### Calorie Prediction
Input parameters:
- Age: 25
- Gender: Male
- Height: 175 cm
- Working Type: Office Job
- Sleep Hours: 8

Output: Personalized daily calorie needs

### Diet Recommendation
Input parameters:
- Age: 30
- Gender: Female
- Height: 165 cm
- Weight: 70 kg
- Activity Level: Moderately Active
- Goal: Weight Loss

Output: Customized diet plan with macronutrient targets

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Built for AI/ML course project
- Uses ensemble learning techniques
- Implements production-ready web deployment
- Demonstrates end-to-end ML engineering

## 📞 Contact

**AbdullahAziz01**
- GitHub: [@AbdullahAziz01](https://github.com/AbdullahAziz01)
- Project Repository: [NutriGuide-Ai](https://github.com/AbdullahAziz01/NutriGuide-Ai)

---

⭐ **Star this repository** if you find it helpful!