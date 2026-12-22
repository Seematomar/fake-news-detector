
const newsInput = document.getElementById("news");

const analyzeBtn = document.getElementById("analyzeBtn");

const loading = document.getElementById("loading");

const resultBox = document.getElementById("result");

const errorBox = document.getElementById("error");


// Character counter

newsInput.addEventListener("input", function() {

    document.getElementById("charCount").innerText =
        newsInput.value.length + " / 10000";

});


// AI News Detection

async function checkNews() {

    const news = newsInput.value.trim();

    if (news.length < 30) {

        showError("Please enter at least 30 characters.");

        return;

    }

    if (news.length > 10000) {

        showError("News cannot exceed 10000 characters.");

        return;

    }

    // Reset previous results

    resultBox.hidden = true;

    errorBox.hidden = true;

    loading.hidden = false;

    analyzeBtn.disabled = true;

    try {

        const response = await fetch("/predict", {

            method: "POST",

            headers: {

                "Content-Type": "application/json"

            },

            body: JSON.stringify({

                news: news

            })

        });


        const data = await response.json();


        if (!response.ok) {

            throw new Error(data.error || "Analysis failed.");

        }


        // Display result

        const prediction = data.prediction;

        const title = document.getElementById("prediction");

        const confidence = document.getElementById("confidence");

        const message = document.getElementById("message");

        const icon = document.getElementById("resultIcon");


        if (prediction === "FAKE") {

            title.innerText = "⚠️ FAKE NEWS";

            title.style.color = "#dc2626";

            icon.innerText = "🚨";

            message.innerText =
                "The AI model classified this article as Fake.";

        }

        else {

            title.innerText = "✅ REAL NEWS";

            title.style.color = "#15803d";

            icon.innerText = "✔️";

            message.innerText =
                "The AI model classified this article as Real.";

        }


        confidence.innerText =
            "Model confidence score: " + data.confidence + "%";


        resultBox.hidden = false;


        // Save recent checks in browser

        saveHistory(news, prediction);


    }

    catch(error) {

        showError(error.message);

    }

    finally {

        loading.hidden = true;

        analyzeBtn.disabled = false;

    }

}


// Error message

function showError(message) {

    errorBox.innerText = message;

    errorBox.hidden = false;

}


// Save recent searches

function saveHistory(news, prediction) {

    let history = JSON.parse(
        localStorage.getItem("newsHistory") || "[]"
    );

    history.unshift({

        news: news.substring(0, 100),

        prediction: prediction,

        date: new Date().toLocaleString()

    });

    history = history.slice(0, 10);

    localStorage.setItem(
        "newsHistory",
        JSON.stringify(history)
    );

}
