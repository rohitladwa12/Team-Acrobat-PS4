import React from 'react';
import { 
  LayoutDashboard, 
  Activity, 
  BarChart3, 
  Layers, 
  ShieldAlert, 
  PlayCircle,
  Grid
} from 'lucide-react';

const Sidebar = ({ activePage, setActivePage }) => {
  const menuItems = [
    { id: 'dashboard', label: 'Problem Overview', icon: LayoutDashboard },
    { id: 'precision', label: 'Precision Heatmap', icon: Grid },
    { id: 'geometry', label: 'Geometry Stats', icon: Layers },
    { id: 'convergence', label: 'Convergence', icon: Activity },
    { id: 'evaluation', label: 'Evaluation', icon: BarChart3 },
    { id: 'failure', label: 'Failure Analysis', icon: ShieldAlert },
    { id: 'replay', label: 'Replay Viewer', icon: PlayCircle },
  ];

  return (
    <aside className="w-64 bg-[#161b22] border-r border-[#30363d] flex flex-col">
      <div className="p-6">
        <h1 className="text-2xl font-bold gradient-text">AGAP</h1>
        <p className="text-xs text-[#8b949e] uppercase tracking-widest mt-1">Precision Agent</p>
      </div>
      
      <nav className="flex-1 mt-4 px-3 space-y-1">
        {menuItems.map((item) => (
          <button
            key={item.id}
            onClick={() => setActivePage(item.id)}
            className={`w-full flex items-center px-4 py-3 text-sm font-medium rounded-lg transition-colors ${
              activePage === item.id 
                ? 'bg-[#2a9d8f]/10 text-[#2a9d8f] border border-[#2a9d8f]/20' 
                : 'text-[#8b949e] hover:bg-[#30363d] hover:text-[#e6edf3]'
            }`}
          >
            <item.icon className="w-5 h-5 mr-3" />
            {item.label}
          </button>
        ))}
      </nav>
      
      <div className="p-6 border-t border-[#30363d]">
        <div className="flex items-center space-x-3 text-xs text-[#8b949e]">
          <div className="w-2 h-2 rounded-full bg-green-500 animate-pulse"></div>
          <span>Engine Online</span>
        </div>
      </div>
    </aside>
  );
};

export default Sidebar;
