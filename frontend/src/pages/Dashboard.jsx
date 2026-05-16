import React from 'react';
import { Brain, Zap, Target } from 'lucide-react';

const Dashboard = ({ stats }) => {
  return (
    <div className="space-y-8 max-w-6xl">
      <header>
        <h2 className="text-3xl font-bold text-[#e6edf3]">Problem Overview</h2>
        <p className="text-[#8b949e] mt-2">Adaptive Geometry-Aligned Precision for Associative Memory</p>
      </header>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        <div className="scientific-card">
          <div className="w-12 h-12 bg-[#2a9d8f]/10 rounded-full flex items-center justify-center mb-4">
            <Brain className="text-[#2a9d8f]" />
          </div>
          <h3 className="text-xl font-semibold mb-2">Associative Memory</h3>
          <p className="text-sm text-[#8b949e]">
            Stored patterns act as attractors in a high-dimensional energy landscape. 
            Corruption moves the query away from its target basin.
          </p>
        </div>
        
        <div className="scientific-card">
          <div className="w-12 h-12 bg-[#e9c46a]/10 rounded-full flex items-center justify-center mb-4">
            <Zap className="text-[#e9c46a]" />
          </div>
          <h3 className="text-xl font-semibold mb-2">The Anisotropy Problem</h3>
          <p className="text-sm text-[#8b949e]">
            Varying attractor stability creates "stretched" basins, causing retrieval 
            failure or slow convergence in dominant directions.
          </p>
        </div>

        <div className="scientific-card">
          <div className="w-12 h-12 bg-[#f4a261]/10 rounded-full flex items-center justify-center mb-4">
            <Target className="text-[#f4a261]" />
          </div>
          <h3 className="text-xl font-semibold mb-2">AGAP Solution</h3>
          <p className="text-sm text-[#8b949e]">
            Dynamically reshapes geometry using adaptive precision vectors, 
            balancing the eigenspectrum for robust convergence.
          </p>
        </div>
      </div>

      <div className="scientific-card">
        <h3 className="text-xl font-semibold mb-4">System State</h3>
        <div className="grid grid-cols-2 md:grid-cols-4 gap-8">
          <div>
            <span className="block text-xs text-[#8b949e] uppercase">Stored Patterns (N)</span>
            <span className="text-2xl font-mono text-[#2a9d8f]">{stats?.n || 10}</span>
          </div>
          <div>
            <span className="block text-xs text-[#8b949e] uppercase">Dimensions (D)</span>
            <span className="text-2xl font-mono text-[#2a9d8f]">{stats?.d || 100}</span>
          </div>
          <div>
            <span className="block text-xs text-[#8b949e] uppercase">Anisotropy Ratio</span>
            <span className="text-2xl font-mono text-[#e9c46a]">{stats?.anisotropy?.toFixed(2) || '1.42'}</span>
          </div>
          <div>
            <span className="block text-xs text-[#8b949e] uppercase">Precision Constraints</span>
            <span className="text-2xl font-mono text-[#f4a261]">0.1 - 10.0</span>
          </div>
        </div>
      </div>
    </div>
  );
};

export default Dashboard;
