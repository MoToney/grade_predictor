<strong> **DO NOT DISTRIBUTE OR PUBLICLY POST SOLUTIONS TO THESE LABS. MAKE ALL FORKS OF THIS REPOSITORY WITH SOLUTION CODE PRIVATE. PLEASE REFER TO THE STUDENT CODE OF CONDUCT AND ETHICAL EXPECTATIONS FOR COLLEGE OF INFORMATION TECHNOLOGY STUDENTS FOR SPECIFICS. ** </strong>

# WESTERN GOVERNORS UNIVERSITY

## D683 – ADVANCED AI AND ML

Welcome to Advanced AI and ML!

For specific task instructions and requirements for this assessment, please refer to the course page.

## Requirements

### Software:

- Python 3.13
- Libraries: `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `catboost`
- Recommended IDEs: PyCharm, VS Code, or Jupyter Notebook

### Hardware:

- Minimum: 8 GB RAM
- Recommended: Multi-core processor for faster model training

---

## Instructions

1. **Clone the repository**  
   Use the following command in your terminal:

``` bash
   git clone git@gitlab.com:wgu-gitlab-environment/student- 
   repos/mtoney12/d683-advanced-ai-and-ml.git
```

2. **Open the project in your preferred IDE**
   (e.g., PyCharm, VS Code)

3. **Set up your environment**
   Ensure Python 3.13 is installed, and install required packages (scikit-learn, pandas, etc):

``` bash
   pip install -r requirements.txt
```

4. Run the main model (Random Forest)

``` bash
   python main.py
```

5. **Explore alternative models (optional)**
   Additional models (e.g., Gradient Boosted Trees, Extremely Randomized Trees are available in the
   as well.
   Example:

   ``` bash
    python main.py --model gradient_boosting
     ```

6. **Note on data leakage**
   The default dataset excludes the G1 and G2 features (first and second period grades) to avoid data leakage and adds
   feature engineering.
   If you'd like to explore results with G1 and G2 or without feature engineering, use the alternate CSVs:
   `processed_all_features.csv` or `processed_no_grade_features.csv`

### Output

After running the model, the terminal will display performance metrics such as

- **RMSE**
- **MAE**
- **R²**

```
Regression Evaluation: RMSE=3.3419, MAE=2.5769, R2=0.4986

```

---

### Performance of Model (RF)
###### RMSE(3.3419) and MAE(2.5769) 
   - indicate that the model is off by around 15% which is not ideal but is good enough for rough estimation. 
   - It appears that there are large errors at times. 
###### R2(0.4986)
   - indicates that the model explains 50% of the variance, which is good for a real-worls dataset the feature engineering applied made a meaningful contribution to the model. 