async function updatePrediction() {

    try {

        const response = await fetch("/prediction");

        const data = await response.json();

        document.getElementById("prediction").innerText =
            data.prediction;

        document.getElementById("confidence").innerText =
            data.confidence + "%";

        document.getElementById("words").innerText =
            data.words;

        document.getElementById("sentence").innerText =
            data.sentence || "Waiting for translation...";

    }
    catch (error) {

        console.log(error);

    }
}

setInterval(updatePrediction, 500);

updatePrediction();


// ----------------------
// Speak Button
// ----------------------

document.querySelector(".speak-btn")
.addEventListener("click", async () => {

    await fetch("/speak", {
        method: "POST"
    });

});


// ----------------------
// Clear Button
// ----------------------

document.querySelector(".clear-btn")
.addEventListener("click", async () => {

    await fetch("/clear", {
        method: "POST"
    });

});