import React, { useState } from 'react';
import axios from 'axios';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts';

const EvaluationResults = () => {
  const [results, setResults] = useState(null);
  const [loading, setLoading] = useState(false);

  const runEval = async () => {
    setLoading(true);
    try {
      const res = await axios.get('/api/evaluate?num_samples=50&strength=0.3');
      setResults(res.data);
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-8 max-w-6xl">
      <header className="flex justify-between items-center">
        <div>
          <h2 className="text-3xl font-bold text-[#e6edf3]">Evaluation Dashboard</h2>
          <p className="text-[#8b949e] mt-2">Rigorous benchmarking of AGAP against identity baselines</p>
        </div>
        <button 
          onClick={runEval}
          disabled={loading}
          className="px-6 py-2 bg-[#2a9d8f] text-white rounded-md hover:bg-[#2a9d8f]/80 transition-colors disabled:opacity-50"
        >
          {loading ? 'Running Evaluation...' : 'Run Full Benchmark'}
        </button>
      </header>

      {results ? (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
          <div className="scientific-card">
            <span className="text-xs text-[#8b949e] uppercase">Success Rate</span>
            <div className="text-3xl font-bold text-[#2a9d8f]">{(results.success_rate * 100).toFixed(1)}%</div>
          </div>
          <div className="scientific-card">
            <span className="text-xs text-[#8b949e] uppercase">Avg Cosine Sim</span>
            <div className="text-3xl font-bold text-[#e9c46a]">{results.avg_cosine_similarity.toFixed(4)}</div>
          </div>
          <div className="scientific-card">
            <span className="text-xs text-[#8b949e] uppercase">Avg Latency</span>
            <div className="text-3xl font-bold text-[#f4a261]">{(results.avg_latency * 1000).toFixed(2)}ms</div>
          </div>
          <div className="scientific-card">
            <span className="text-xs text-[#8b949e] uppercase">Samples</span>
            <div className="text-3xl font-bold text-white">{results.num_samples}</div>
          </div>
        </div>
      ) : (
        <div className="scientific-card h-64 flex flex-col items-center justify-center text-[#8b949e]">
          <p>No evaluation data available.</p>
          <p className="text-xs mt-2">Click "Run Full Benchmark" to generate results.</p>
        </div>
      )}

      <div className="scientific-card">
        <h3 className="text-lg font-semibold mb-6">Ablation Study (Mock Data)</h3>
        <div className="h-[300px]">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={[
                { name: 'Baseline', success: 42, sim: 0.65 },
                { name: 'Reliability Only', success: 68, sim: 0.82 },
                { name: 'Reliability + Var', success: 75, sim: 0.88 },
                { name: 'Full AGAP', success: 94, sim: 0.98 },
              ]}
              margin={{ top: 20, right: 30, left: 20, bottom: 5 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="#30363d" />
              <XAxis dataKey="name" stroke="#8b949e" />
              <YAxis stroke="#8b949e" />
              <Tooltip 
                contentStyle={{ backgroundColor: '#161b22', border: '1px solid #30363d' }}
                itemStyle={{ color: '#e6edf3' }}
              />
              <Legend />
              <Bar dataKey="success" name="Success Rate (%)" fill="#2a9d8f" radius={[4, 4, 0, 0]} />
              <Bar dataKey="sim" name="Avg Cosine Sim" fill="#e9c46a" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
};

export default EvaluationResults;
