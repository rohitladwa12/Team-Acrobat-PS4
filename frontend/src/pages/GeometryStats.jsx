import React from 'react';
import Plot from 'react-plotly.js';

const GeometryStats = ({ stats }) => {
  return (
    <div className="space-y-8 max-w-6xl">
      <header>
        <h2 className="text-3xl font-bold text-[#e6edf3]">Geometry Visualization</h2>
        <p className="text-[#8b949e] mt-2">Analyzing the eigenspectrum and anisotropy of the memory manifold</p>
      </header>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="scientific-card">
          <h3 className="text-lg font-semibold mb-4 text-[#2a9d8f]">Global Eigenspectrum</h3>
          {stats?.eigenvalues ? (
            <Plot
              data={[{
                y: stats.eigenvalues.slice().reverse(),
                type: 'scatter',
                mode: 'lines+markers',
                marker: { color: '#2a9d8f' },
                line: { color: '#2a9d8f', width: 2 }
              }]}
              layout={{
                width: 500,
                height: 350,
                paper_bgcolor: 'rgba(0,0,0,0)',
                plot_bgcolor: 'rgba(0,0,0,0)',
                font: { color: '#8b949e' },
                margin: { t: 20, b: 40, l: 50, r: 20 },
                xaxis: { title: 'Rank', gridcolor: '#30363d' },
                yaxis: { title: 'Eigenvalue', type: 'log', gridcolor: '#30363d' }
              }}
              config={{ responsive: true }}
            />
          ) : (
            <div className="h-[350px] flex items-center justify-center text-[#8b949e]">Loading eigenvalues...</div>
          )}
        </div>

        <div className="scientific-card">
          <h3 className="text-lg font-semibold mb-4 text-[#e9c46a]">Dimension Variance</h3>
          {stats?.variance ? (
            <Plot
              data={[{
                y: stats.variance,
                type: 'bar',
                marker: { color: '#e9c46a' },
              }]}
              layout={{
                width: 500,
                height: 350,
                paper_bgcolor: 'rgba(0,0,0,0)',
                plot_bgcolor: 'rgba(0,0,0,0)',
                font: { color: '#8b949e' },
                margin: { t: 20, b: 40, l: 50, r: 20 },
                xaxis: { title: 'Dimension', gridcolor: '#30363d' },
                yaxis: { title: 'Variance', gridcolor: '#30363d' }
              }}
              config={{ responsive: true }}
            />
          ) : (
            <div className="h-[350px] flex items-center justify-center text-[#8b949e]">Loading variance...</div>
          )}
        </div>
      </div>

      <div className="scientific-card border-l-4 border-[#f4a261]">
        <h3 className="text-lg font-semibold mb-2 text-[#f4a261]">Why Geometry Balancing Matters</h3>
        <p className="text-sm text-[#8b949e] leading-relaxed">
          High anisotropy (large spread between eigenvalues) indicates that some directions in the pattern space 
          dominate the retrieval dynamics. This creates "deep valleys" where the system gets stuck, or 
          "shallow plains" where it fails to converge. AGAP uses <strong>Spectral Balancing</strong> 
          by weighting the precision vector inversely proportional to the square root of the eigenvalues, 
          effectively "leveling" the energy landscape and ensuring uniform convergence rates across all pattern features.
        </p>
      </div>
    </div>
  );
};

export default GeometryStats;
