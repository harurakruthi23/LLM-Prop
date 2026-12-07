// ======================================
// LLM-Prop++ DASHBOARD JAVASCRIPT
// ======================================


// Get HTML elements

const descriptionInput = document.getElementById("description");

const cifFileInput = document.getElementById("cifFile");

const cifTextInput = document.getElementById("cifText");

const predictButton = document.getElementById("predictButton");

const statusMessage = document.getElementById("statusMessage");


// ======================================
// 1. CIF FILE UPLOAD
// ======================================

cifFileInput.addEventListener("change", function () {

    const file = this.files[0];

    if (!file) {
        return;
    }

    if (!file.name.toLowerCase().endsWith(".cif")) {

        statusMessage.textContent = "Please upload a valid CIF file.";

        this.value = "";

        return;
    }

    const reader = new FileReader();

    reader.onload = function (event) {

        cifTextInput.value = event.target.result;

        statusMessage.textContent = "CIF file uploaded successfully!";

    };

    reader.onerror = function () {

        statusMessage.textContent = "Unable to read the CIF file.";

    };

    reader.readAsText(file);

});


// ======================================
// 2. PREDICT MATERIAL PROPERTIES
// ======================================

async function predictMaterial() {

    const description = descriptionInput.value.trim();

    const cif = cifTextInput.value.trim();


    // Validate inputs

    if (!description) {

        statusMessage.textContent =
            "Please enter the material description.";

        return;
    }

    if (!cif) {

        statusMessage.textContent =
            "Please upload or paste a CIF structure.";

        return;
    }


    // Show loading message

    predictButton.disabled = true;

    predictButton.textContent = "Predicting...";

    statusMessage.textContent =
        "Analyzing crystal structure and generating predictions. Please wait...";


    // Clear previous results

    document.getElementById("bandGap").textContent = "--";

    document.getElementById("volume").textContent = "--";

    document.getElementById("bandGapType").textContent = "--";

    document.getElementById("directProbability").textContent = "--";


    try {

        // Send input to Flask backend

        const response = await fetch("http://127.0.0.1:5000/predict", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({

                description: description,

                cif: cif

            })

        });


        const data = await response.json();


        // Check backend response

        if (!response.ok || data.status !== "success") {

            throw new Error(
                data.message || data.error || "Prediction failed."
            );

        }


        // Get prediction results

        const predictions = data.predictions;


        // Display Band Gap

        document.getElementById("bandGap").textContent =
            predictions.band_gap.toFixed(4);


        // Display Volume

        document.getElementById("volume").textContent =
            predictions.volume.toFixed(4);


        // Display Band Gap Type

        document.getElementById("bandGapType").textContent =
            predictions.band_gap_type;


        // Display Direct Band Gap Score

        document.getElementById("directProbability").textContent =
            (predictions.direct_probability * 100).toFixed(2) + "%";


        statusMessage.textContent =
            "Predictions generated successfully!";


    } catch (error) {

        console.error("Prediction error:", error);

        statusMessage.textContent =
            "Error: " + error.message;

    } finally {

        predictButton.disabled = false;

        predictButton.textContent = "Predict Properties →";

    }

}