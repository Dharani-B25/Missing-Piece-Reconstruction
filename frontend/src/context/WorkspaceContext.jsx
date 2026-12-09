import React, { createContext, useContext, useState } from 'react';

const WorkspaceContext = createContext(null);

export function WorkspaceProvider({ children }) {
  const [activeImage, setActiveImage] = useState(null);
  const [detectionResult, setDetectionResult] = useState(null);
  const [severityReport, setSeverityReport] = useState(null);
  const [savedMasks, setSavedMasks] = useState([]);
  const [statusMessage, setStatusMessage] = useState(null);
  const [errorMessage, setErrorMessage] = useState(null);

  return (
    <WorkspaceContext.Provider
      value={{
        activeImage,
        setActiveImage,
        detectionResult,
        setDetectionResult,
        severityReport,
        setSeverityReport,
        savedMasks,
        setSavedMasks,
        statusMessage,
        setStatusMessage,
        errorMessage,
        setErrorMessage,
      }}
    >
      {children}
    </WorkspaceContext.Provider>
  );
}

export function useWorkspace() {
  const ctx = useContext(WorkspaceContext);
  if (!ctx) throw new Error('useWorkspace must be used inside WorkspaceProvider');
  return ctx;
}
