import React, { useState, useEffect } from 'react';
import axios from 'axios';
import Plot from 'react-plotly.js';

const PrecisionHeatmap = () => {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);

  const fetchRetreival = async () => {
    setLoading(true);
    try {
      // Get a corrupted sample
      const corruptRes = await axios.post('/api/corrupt', { idx: 0, strength: 0.3 });
      const retrieveRes = await axios.post('/api/retrieve', { query: corruptRes.data.corrupted });
      setData(retrieveRes.data);
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchRetreival();
  }, []);

  return (
    <div className="space-y-8 max-w-6xl">
      <header className="flex justify-between items-center">
        <div>
          <h2 className="text-3xl font-bold text-[#e6edf3]">Precision Heatmap</h2>
          <p className="text-[#8b949e] mt-2">Visualizing per-dimension adaptive confidence allocation</p>
        </div>
        <button 
          onClick={fetchRetreival}
          className="px-4 py-2 bg-[#2a9d8f] text-white rounded-md hover:bg-[#2a9d8f]/80 transition-colors"
        >
          Generate New Sample
        </button>
      </header>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="scientific-card">
          <h3 className="text-lg font-semibold mb-4 text-[#e9c46a]">Adaptive Precision Vector</h3>
          {data ? (
            <Plot
              data={[{
                z: [data.precision],
                type: 'heatmap',
                colorscale: 'Viridis',
                showscale: true,
              }]}
              layout={{
                width: 500,
                height: 300,
                paper_bgcolor: 'rgba(0,0,0,0)',
                plot_bgcolor: 'rgba(0,0,0,0)',
                font: { color: '#8b949e' },
                margin: { t: 0, b: 0, l: 30, r: 0 },
                xaxis: { title: 'Dimension Index' },
                yaxis: { visible: false }
              }}
              config={{ responsive: true }}
            />
          ) : (
            <div className="h-[300px] flex items-center justify-center text-[#8b949e]">Loading heatmap...</div>
          )}
        </div>

        <div className="scientific-card">
          <h3 className="text-lg font-semibold mb-4 text-[#2a9d8f]">Retrieve Comparison</h3>
          <div className="space-y-4">
            <div>
              <span className="text-xs text-[#8b949e] uppercase">Retrieval Success</span>
              <div className={`text-xl font-bold ${data?.metrics?.success ? 'text-green-500' : 'text-red-500'}`}>
                {data?.metrics?.success ? 'PERFECT RECOVERY' : 'CONVERGENCE FAILED'}
              </div>
            </div>
            <div>
              <span className="text-xs text-[#8b949e] uppercase">Cosine Similarity</span>
              <div className="text-xl font-mono text-[#e6edf3]">{data?.metrics?.cosine_similarity?.toFixed(4) || '0.0000'}</div>
            </div>
          </div>
        </div>
      </div>

      <div className="scientific-card">
        <h3 className="text-lg font-semibold mb-2">Mathematical Intuition</h3>
        <p className="text-sm text-[#8b949e] leading-relaxed">
          The heatmap above shows the <strong>Adaptive Precision</strong> vector $\mathbf{p}$ calculated for the current query. 
          Bright areas represent dimensions where the engine has high confidence (reliability), 
          while dark areas represent suppressed dimensions (likely corrupted). 
          By element-wise weighting the query before retrieval, we effectively 
          "mask" noise and emphasize features that align with the memory geometry.
        </p>
      </div>
    </div>
  );
};

export default PrecisionHeatmap;
