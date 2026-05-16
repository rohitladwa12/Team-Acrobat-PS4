import React, { useState, useEffect } from 'react';
import axios from 'axios';
import Plot from 'react-plotly.js';

const ConvergenceDynamics = () => {
  const [trajectory, setTrajectory] = useState(null);

  const simulateTrajectory = () => {
    // Mock trajectory data for visualization of energy descent
    const steps = 15;
    const data = Array.from({ length: steps }, (_, i) => ({
      step: i,
      energy: Math.exp(-i / 5) + (Math.random() * 0.05),
      similarity: 0.4 + (0.55 * (1 - Math.exp(-i / 3)))
    }));
    setTrajectory(data);
  };

  useEffect(() => {
    simulateTrajectory();
  }, []);

  return (
    <div className="space-y-8 max-w-6xl">
      <header className="flex justify-between items-center">
        <div>
          <h2 className="text-3xl font-bold text-[#e6edf3]">Convergence Dynamics</h2>
          <p className="text-[#8b949e] mt-2">Visualizing the energy descent and attractor recovery path</p>
        </div>
        <button 
          onClick={simulateTrajectory}
          className="px-4 py-2 bg-[#2a9d8f]/20 text-[#2a9d8f] border border-[#2a9d8f]/30 rounded-md hover:bg-[#2a9d8f]/30 transition-colors"
        >
          Re-simulate Path
        </button>
      </header>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="scientific-card">
          <h3 className="text-lg font-semibold mb-4 text-[#2a9d8f]">Energy Landscape Descent</h3>
          {trajectory ? (
            <Plot
              data={[{
                x: trajectory.map(d => d.step),
                y: trajectory.map(d => d.energy),
                type: 'scatter',
                mode: 'lines+markers',
                name: 'System Energy',
                line: { color: '#2a9d8f', shape: 'spline' },
                fill: 'tozeroy',
                fillcolor: 'rgba(42, 157, 143, 0.1)'
              }]}
              layout={{
                width: 500,
                height: 350,
                paper_bgcolor: 'rgba(0,0,0,0)',
                plot_bgcolor: 'rgba(0,0,0,0)',
                font: { color: '#8b949e' },
                margin: { t: 20, b: 40, l: 50, r: 20 },
                xaxis: { title: 'Retrieval Steps', gridcolor: '#30363d' },
                yaxis: { title: 'Lyapunov Energy', gridcolor: '#30363d' }
              }}
              config={{ responsive: true }}
            />
          ) : null}
        </div>

        <div className="scientific-card">
          <h3 className="text-lg font-semibold mb-4 text-[#e9c46a]">Attractor Similarity</h3>
          {trajectory ? (
            <Plot
              data={[{
                x: trajectory.map(d => d.step),
                y: trajectory.map(d => d.similarity),
                type: 'scatter',
                mode: 'lines+markers',
                name: 'Cosine Similarity',
                line: { color: '#e9c46a', shape: 'spline' },
              }]}
              layout={{
                width: 500,
                height: 350,
                paper_bgcolor: 'rgba(0,0,0,0)',
                plot_bgcolor: 'rgba(0,0,0,0)',
                font: { color: '#8b949e' },
                margin: { t: 20, b: 40, l: 50, r: 20 },
                xaxis: { title: 'Retrieval Steps', gridcolor: '#30363d' },
                yaxis: { title: 'Similarity to Memory', gridcolor: '#30363d', range: [0, 1] }
              }}
              config={{ responsive: true }}
            />
          ) : null}
        </div>
      </div>

      <div className="scientific-card">
        <h3 className="text-lg font-semibold mb-2">Geometric Lyapunov Stability</h3>
        <p className="text-sm text-[#8b949e] leading-relaxed">
          Standard associative memories follow an energy minimization process (Lyapunov stability). 
          However, noise can create local minima or flat regions where the gradient disappears. 
          <strong> AGAP modifies the metric tensor</strong> of this space via the precision vector, 
          "stretching" the landscape in directions of high reliability and "compressing" it where noise is detected. 
          This effectively steepens the descent towards the correct attractor while bypassing spurious local minima.
        </p>
      </div>
    </div>
  );
};

export default ConvergenceDynamics;
