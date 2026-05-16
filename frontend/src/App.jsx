import React, { useState, useEffect } from 'react';
import axios from 'axios';
import Sidebar from './components/Sidebar';
import Dashboard from './pages/Dashboard';
import PrecisionHeatmap from './pages/PrecisionHeatmap';
import GeometryStats from './pages/GeometryStats';
import ConvergenceDynamics from './pages/ConvergenceDynamics';
import EvaluationResults from './pages/EvaluationResults';
import FailureAnalysis from './pages/FailureAnalysis';
import ReplayViewer from './pages/ReplayViewer';

const App = () => {
  const [activePage, setActivePage] = useState('dashboard');
  const [engineStats, setEngineStats] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    // Initialize engine on load
    const initEngine = async () => {
      try {
        const res = await axios.post('/api/init', { n: 10, d: 100 });
        setEngineStats(res.data);
      } catch (err) {
        console.error("Failed to initialize engine", err);
      } finally {
        setLoading(false);
      }
    };
    initEngine();
  }, []);

  const renderPage = () => {
    switch (activePage) {
      case 'dashboard': return <Dashboard stats={engineStats} />;
      case 'precision': return <PrecisionHeatmap />;
      case 'geometry': return <GeometryStats stats={engineStats} />;
      case 'convergence': return <ConvergenceDynamics />;
      case 'evaluation': return <EvaluationResults />;
      case 'failure': return <FailureAnalysis />;
      case 'replay': return <ReplayViewer />;
      default: return <Dashboard />;
    }
  };

  if (loading) {
    return (
      <div className="flex items-center justify-center h-screen bg-[#0b0e14]">
        <div className="text-2xl font-bold gradient-text animate-pulse">Initializing AGAP Engine...</div>
      </div>
    );
  }

  return (
    <div className="flex h-screen overflow-hidden bg-[#0b0e14]">
      <Sidebar activePage={activePage} setActivePage={setActivePage} />
      <main className="flex-1 overflow-y-auto p-8">
        {renderPage()}
      </main>
    </div>
  );
};

export default App;
