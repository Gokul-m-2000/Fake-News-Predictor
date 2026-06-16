import React, { useState } from "react";

function App() {
  const [inputText, setInputText] = useState("");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const handleSubmit = async () => {
    setError(""); // Reset error

    if (!inputText.trim()) {
      setResult(null); // Clear previous result
      setError("❗ No input provided. Please enter a claim to check.");
      return;
    }

    setLoading(true);

    try {
      const response = await fetch("http://127.0.0.1:5000/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: inputText }),
      });

      const data = await response.json();
      console.log("Received prediction:", data);

      if (data.error) {
        setResult(null);
        setError(`❗ ${data.error}`);
      } else {
        setResult(data);
      }
    } catch (err) {
      setError("❗ Failed to connect to the API.");
      console.error("API error:", err);
    } finally {
      setLoading(false);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  };

  const getPredictionColor = (label) => {
    if (label?.toLowerCase().includes("fake")) return "text-red-600";
    if (label?.toLowerCase().includes("real")) return "text-green-600";
    return "text-gray-700";
  };

  return (
    <div className="min-h-screen bg-white flex items-center justify-center p-4">
      <div className="max-w-xl w-full bg-gray-100 p-6 rounded-2xl shadow-xl">
        <h1 className="text-4xl font-bold mb-2 text-center text-black">
          Fake News Predictor
        </h1>
        <p className="text-center text-gray-600 mb-6">
          Our AI analyzes patterns in the text to estimate credibility
        </p>

        <textarea
          className="w-full h-32 p-4 border border-gray-300 rounded-lg resize-none focus:outline-none focus:ring-2 focus:ring-black"
          placeholder="Paste news article or headline here... (Press Enter to submit)"
          value={inputText}
          onChange={(e) => setInputText(e.target.value)}
          onKeyDown={handleKeyDown}
        />

        <button
          onClick={handleSubmit}
          className="w-full mt-4 bg-black text-white py-3 rounded-lg font-semibold hover:bg-gray-800 transition"
        >
          Analyze Text
        </button>

        {loading && (
          <p className="text-center text-sm text-gray-500 mt-3">
            Analyzing text...
          </p>
        )}

        {error && (
          <p className="text-center text-red-600 font-medium mt-3">{error}</p>
        )}

        {result && !error && (
          <div className="mt-6 bg-white p-6 rounded-xl shadow-inner text-center">
            <p
              className={`text-xl font-semibold mb-2 ${getPredictionColor(
                result.label
              )}`}
            >
              Prediction: {result.label}
            </p>

            {result.link && (
              <p className="text-sm text-blue-600 break-words mb-3">
                <a
                  href={result.link}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="underline"
                >
                  Read Full Fact Check
                </a>
              </p>
            )}

            <p className="text-md mb-1">
              <strong>Source:</strong> {result.source || "—"}
            </p>
            <p className="text-md">
              <strong>Confidence:</strong>{" "}
              {result.confidence !== null ? `${result.confidence}%` : "—"}
            </p>
          </div>
        )}
      </div>
    </div>
  );
}

export default App;


