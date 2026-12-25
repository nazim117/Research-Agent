import { useState } from 'react';
import { IconNotion, IconX } from '../icons.jsx';
import { useLocalStorageState } from '../shared/useLocalStorageState.js';
import SettingsRail from './SettingsRail.jsx';
import GeneralTab from './tabs/GeneralTab.jsx';
import LlmModelsTab from './tabs/LlmModelsTab.jsx';
import EmbeddingsTab from './tabs/EmbeddingsTab.jsx';
import WebSearchTab from './tabs/WebSearchTab.jsx';
import NotionTab from './tabs/NotionTab.jsx';
import AdvancedTab from './tabs/AdvancedTab.jsx';
import MarketplaceTab from './tabs/MarketplaceTab.jsx';
import '../wizard/wizard.css';
import './settings.css';

const TAB_TITLES = {
  general: 'General',
  'llm-models': 'LLM Models',
  embeddings: 'Embeddings',
  'web-search': 'Web search',
  notion: 'Notion',
  advanced: 'Advanced',
  marketplace: 'Marketplace',
};

export default function SettingsPage({ onClose, projects, activeId, onSelectProject, onRefreshProjects, setToast }) {
  const [savedTab, setActiveTab] = useLocalStorageState('settingsTab', 'general');
  const activeTab = savedTab in TAB_TITLES ? savedTab : 'general'; // a saved tab may be gone
  const [hasUnsavedChanges, setHasUnsavedChanges] = useState(false);

  function guardedNavigate(action) {
    if (hasUnsavedChanges && !window.confirm('You have unsaved changes in Advanced settings. Discard them?')) {
      return;
    }
    setHasUnsavedChanges(false);
    action();
  }

  function handleSelectTab(tab) {
    if (tab === activeTab) return;
    guardedNavigate(() => setActiveTab(tab));
  }

  function handleClose() {
    guardedNavigate(onClose);
  }

  return (
    <div className="settings-overlay" data-testid="settings-page">
      <div className="wizard-topbar">
        <span className="wizard-logo">Settings</span>
        <div className="wizard-topbar-actions">
          <button className="icon-btn" onClick={handleClose} aria-label="Close settings" data-testid="settings-close">
            <IconX /> Close
          </button>
        </div>
      </div>

      <div className="settings-body">
        <SettingsRail activeTab={activeTab} onSelectTab={handleSelectTab} />

        <div className="settings-content">
          <div className="settings-tab-scroll">
            <div className="wizard-step-title">
              {activeTab === 'notion' && <IconNotion />}
              {TAB_TITLES[activeTab]}
              {activeTab === 'advanced' && hasUnsavedChanges && (
                <span className="settings-dirty-badge">unsaved</span>
              )}
            </div>

            {activeTab === 'general' && (
              <GeneralTab
                projects={projects}
                activeId={activeId}
                onSelectProject={onSelectProject}
                onRefreshProjects={onRefreshProjects}
                setToast={setToast}
              />
            )}
            {activeTab === 'llm-models' && <LlmModelsTab />}
            {activeTab === 'embeddings' && <EmbeddingsTab />}
            {activeTab === 'web-search' && <WebSearchTab />}
            {activeTab === 'notion' && <NotionTab project={projects.find(p => p.id === activeId)} />}
            {activeTab === 'advanced' && <AdvancedTab onDirtyChange={setHasUnsavedChanges} setToast={setToast} />}
            {activeTab === 'marketplace' && <MarketplaceTab />}
          </div>
        </div>
      </div>
    </div>
  );
}
