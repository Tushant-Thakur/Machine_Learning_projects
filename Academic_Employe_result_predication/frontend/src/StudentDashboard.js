import React, { useState } from "react";

function StudentDashboard() {
  const [formData, setFormData] = useState({
    gender: "",
    "race/ethnicity": "",
    lunch: "",
    "test preparation course": "",
    "math score": "",
    "reading score": "",
    "writing score": "",
    "parental level of education": "",
  });

  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  const handleChange = (e) => {
    setFormData({ ...formData, [e.target.name]: e.target.value });
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError("");
    setResult("");

    try {
      const fixedData = {
        ...formData,
        "math score": Number(formData["math score"]),
        "reading score": Number(formData["reading score"]),
        "writing score": Number(formData["writing score"]),
      };

      const res = await fetch("http://127.0.0.1:5000/predict/academic", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(fixedData),
      });

      if (!res.ok) throw new Error("BAD REQUEST");

      const data = await res.json();
      setResult(data);
    } catch (err) {
      console.error("Frontend Error:", err);
      setError("Failed to connect or invalid data format.");
    }
  };

  return (
    <div style={{ padding: "30px" }}>
      <h2>🎓 Academic Performance Predictor</h2>

      <form onSubmit={handleSubmit}>
        <input name="gender" placeholder="gender" onChange={handleChange} /><br />
        <input name="race/ethnicity" placeholder="race/ethnicity" onChange={handleChange} /><br />
        <input name="lunch" placeholder="lunch" onChange={handleChange} /><br />
        <input name="test preparation course" placeholder="test preparation course" onChange={handleChange} /><br />
        <input name="math score" type="number" placeholder="math score" onChange={handleChange} /><br />
        <input name="reading score" type="number" placeholder="reading score" onChange={handleChange} /><br />
        <input name="writing score" type="number" placeholder="writing score" onChange={handleChange} /><br />
        <input name="parental level of education" placeholder="parental level of education" onChange={handleChange} /><br />

        <button type="submit">Predict</button>
      </form>

      {error && <p style={{ color: "red" }}>{error}</p>}
      {result && (
        <div>
          <h3>Result:</h3>
          <pre>{JSON.stringify(result, null, 2)}</pre>
        </div>
      )}
    </div>
  );
}

export default StudentDashboard;
