document.addEventListener("DOMContentLoaded", () => {
    // State
    let activeDisease = "heart_disease";
    let modelStats = null;

    // DOM Elements
    const navTabs = document.querySelectorAll(".nav-tab");
    const formTitle = document.getElementById("form-title");
    const predictionForm = document.getElementById("prediction-form");
    const clearBtn = document.getElementById("clear-btn");
    
    // Panels
    const resultPlaceholder = document.getElementById("result-placeholder-view");
    const loaderView = document.getElementById("loader-view");
    const resultsView = document.getElementById("results-view");
    
    // Result details
    const riskPercentage = document.getElementById("risk-percentage");
    const riskLevelTag = document.getElementById("risk-level-tag");
    const riskInterpretation = document.getElementById("risk-interpretation");
    const recommendationText = document.getElementById("recommendation-text");
    const progressCircle = document.querySelector(".progress-ring__circle");
    
    // Model Accuracy badges
    const rfAcc = document.getElementById("rf-acc");
    const xgbAcc = document.getElementById("xgb-acc");
    const svmAcc = document.getElementById("svm-acc");
    const lrAcc = document.getElementById("lr-acc");

    // Circumference of SVG Progress Ring (2 * PI * r) -> r = 70
    const ringCircumference = 2 * Math.PI * 70;
    progressCircle.style.strokeDasharray = ringCircumference;
    progressCircle.style.strokeDashoffset = ringCircumference;

    // Fetch and display model statistics
    async function fetchModelStats() {
        try {
            const response = await fetch("/api/model_stats");
            if (response.ok) {
                modelStats = await response.json();
                updateAccuracyBadges();
            }
        } catch (error) {
            console.error("Failed to load model accuracy stats:", error);
        }
    }

    // Update the Accuracy badges next to algorithm radio selections
    function updateAccuracyBadges() {
        if (!modelStats || !modelStats[activeDisease]) return;
        
        const stats = modelStats[activeDisease];
        
        if (stats.rf) rfAcc.textContent = `Acc: ${(stats.rf.test_acc * 100).toFixed(1)}%`;
        if (stats.xgb) xgbAcc.textContent = `Acc: ${(stats.xgb.test_acc * 100).toFixed(1)}%`;
        if (stats.svm) svmAcc.textContent = `Acc: ${(stats.svm.test_acc * 100).toFixed(1)}%`;
        if (stats.lr) lrAcc.textContent = `Acc: ${(stats.lr.test_acc * 100).toFixed(1)}%`;
    }

    // Switch active disease form
    function switchDiseaseTab(disease) {
        activeDisease = disease;
        
        // Update nav bar UI
        navTabs.forEach(tab => {
            if (tab.dataset.disease === disease) {
                tab.classList.add("active");
            } else {
                tab.classList.remove("active");
            }
        });

        // Update form title and card presentation
        const titles = {
            heart_disease: "Heart Disease Risk Form",
            diabetes: "Diabetes Risk Form",
            breast_cancer: "Breast Cancer Diagnostic Form"
        };
        formTitle.textContent = titles[disease];

        // Toggle form field groups
        const allFieldGroups = document.querySelectorAll(".disease-fields");
        allFieldGroups.forEach(group => {
            const id = group.getAttribute("id");
            if (id === `fields-${disease}`) {
                group.classList.add("active");
                // Enable inputs inside active group
                group.querySelectorAll("input, select").forEach(input => {
                    input.removeAttribute("disabled");
                });
            } else {
                group.classList.remove("active");
                // Disable inputs in hidden groups so they aren't serialized
                group.querySelectorAll("input, select").forEach(input => {
                    input.setAttribute("disabled", "true");
                });
            }
        });

        // Update badges for algorithm cards
        updateAccuracyBadges();

        // Reset results display to waiting state
        resetResultView();
    }

    // Set SVG progress ring
    function setProgress(percent) {
        const offset = ringCircumference - (percent / 100) * ringCircumference;
        progressCircle.style.strokeDashoffset = offset;
    }

    // Reset prediction results back to placeholder view
    function resetResultView() {
        resultsView.classList.add("hidden");
        loaderView.classList.add("hidden");
        resultPlaceholder.classList.remove("hidden");
        
        // Reset progress indicators
        setProgress(0);
        riskPercentage.textContent = "0%";
    }

    // Clear form fields and result views
    function clearForm() {
        predictionForm.reset();
        
        // Reinstate standard active tab selections if reset cancels default checks
        const activeFieldsGroup = document.getElementById(`fields-${activeDisease}`);
        activeFieldsGroup.querySelectorAll("select").forEach(select => {
            select.selectedIndex = 0;
        });

        resetResultView();
    }

    // Submit patient profile data to endpoint
    async function handleFormSubmit(e) {
        e.preventDefault();
        
        // Determine endpoint route
        const endpointMap = {
            heart_disease: "/api/predict/heart",
            diabetes: "/api/predict/diabetes",
            breast_cancer: "/api/predict/cancer"
        };

        const endpoint = endpointMap[activeDisease];
        
        // Get selected algorithm
        const algorithmInput = document.querySelector('input[name="algorithm"]:checked');
        const selectedAlgo = algorithmInput ? algorithmInput.value : "rf";

        // Create Payload from active inputs
        const formData = new FormData(predictionForm);
        const payload = {};
        
        // Convert input values to numbers since API expects float/double schemas
        formData.forEach((value, key) => {
            if (key !== "algorithm") {
                payload[key] = parseFloat(value);
            }
        });

        // Show loading screen
        resultPlaceholder.classList.add("hidden");
        resultsView.classList.add("hidden");
        loaderView.classList.remove("hidden");

        try {
            const response = await fetch(`${endpoint}?algorithm=${selectedAlgo}`, {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify(payload)
            });

            if (!response.ok) {
                throw new Error("Diagnosis request failed");
            }

            const data = await response.json();
            
            // Artificial timeout for aesthetic clinical loading feel
            setTimeout(() => {
                displayResults(data, selectedAlgo);
            }, 1000);

        } catch (error) {
            console.error(error);
            loaderView.classList.add("hidden");
            resultPlaceholder.classList.remove("hidden");
            alert("Error running diagnosis. Please verify parameters and server status.");
        }
    }

    // Display prediction result cards and metrics
    function displayResults(data, selectedAlgo) {
        loaderView.classList.add("hidden");
        resultsView.classList.remove("hidden");

        const riskVal = data.probability * 100;
        
        // 1. Set risk text & ring percentage
        riskPercentage.textContent = `${riskVal.toFixed(1)}%`;
        setProgress(riskVal);

        // 2. Set colors and tags depending on severity
        riskLevelTag.className = "risk-level-tag"; // Reset classes
        riskLevelTag.textContent = data.risk_level;
        
        // Apply styling according to calculated severity
        if (data.risk_level === "Low Risk") {
            riskLevelTag.classList.add("risk-low");
            document.documentElement.style.setProperty('--accent-color', 'var(--success-color)');
        } else if (data.risk_level === "Moderate Risk") {
            riskLevelTag.classList.add("risk-moderate");
            document.documentElement.style.setProperty('--accent-color', 'var(--warning-color)');
        } else {
            riskLevelTag.classList.add("risk-high");
            document.documentElement.style.setProperty('--accent-color', 'var(--danger-color)');
        }

        // 3. Clinical descriptions
        const interpretationMap = {
            heart_disease: {
                "Low Risk": "Diagnostic scoring indicates a low probability of cardiovascular artery disease. Vitals and cholesterol metrics correlate with healthy ranges.",
                "Moderate Risk": "Elevated blood pressure, heart rate, or cholesterol values suggest potential early-stage cardiovascular warning signs. Lifestyle review is advised.",
                "High Risk": "A significant convergence of clinical metrics (chest pain indicators, fluoroscopy blockages, ST depression) indicates high probability of heart disease."
            },
            diabetes: {
                "Low Risk": "Fasting glucose, BMI, and metabolic markers are currently stable. Risk of insulin resistance is statistically low.",
                "Moderate Risk": "Higher plasma glucose levels or elevated BMI scores suggest standard pre-diabetic risk markers. Recommend dietary assessment.",
                "High Risk": "Plasma glucose and insulin curves display substantial elevation, pointing to a high probability of Type 2 Diabetes onset."
            },
            breast_cancer: {
                "Low Risk": "Cellular mass characteristics (smooth contours, lower area, and perimeter indexes) correspond to standard benign structural traits.",
                "Moderate Risk": "Some structural irregularities (elevated density, perimeter, or texture anomalies) suggest monitoring is recommended.",
                "High Risk": "Mass features (elevated radius, irregular concavity, and high surface area/perimeter ratios) display a high likelihood of malignant breast cancer traits."
            }
        };

        riskInterpretation.textContent = interpretationMap[activeDisease][data.risk_level] || data.recommendation;
        recommendationText.textContent = data.recommendation;

        // 4. Update the comparison bars
        const models = data.all_models;
        
        // Random Forest
        document.getElementById("comp-val-rf").textContent = `${(models.rf.probability * 100).toFixed(1)}%`;
        document.getElementById("comp-fill-rf").style.width = `${models.rf.probability * 100}%`;
        
        // XGBoost
        document.getElementById("comp-val-xgb").textContent = `${(models.xgb.probability * 100).toFixed(1)}%`;
        document.getElementById("comp-fill-xgb").style.width = `${models.xgb.probability * 100}%`;
        
        // SVM
        document.getElementById("comp-val-svm").textContent = `${(models.svm.probability * 100).toFixed(1)}%`;
        document.getElementById("comp-fill-svm").style.width = `${models.svm.probability * 100}%`;
        
        // Logistic Regression
        document.getElementById("comp-val-lr").textContent = `${(models.lr.probability * 100).toFixed(1)}%`;
        document.getElementById("comp-fill-lr").style.width = `${models.lr.probability * 100}%`;
    }

    // Event Listeners
    navTabs.forEach(tab => {
        tab.addEventListener("click", () => {
            const disease = tab.dataset.disease;
            if (disease !== activeDisease) {
                switchDiseaseTab(disease);
            }
        });
    });

    predictionForm.addEventListener("submit", handleFormSubmit);
    clearBtn.addEventListener("click", clearForm);

    // Initialization
    switchDiseaseTab("heart_disease"); // Start with heart disease form active
    fetchModelStats();
});
