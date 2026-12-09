import React from 'react';
import { CssBaseline, ThemeProvider } from '@mui/material';
import theme from './styles/theme';
import { WorkspaceProvider } from './context/WorkspaceContext';
import DamageIdentificationPage from './pages/DamageIdentificationPage';

export default function App() {
  return (
    <ThemeProvider theme={theme}>
      <CssBaseline />
      <WorkspaceProvider>
        <DamageIdentificationPage />
      </WorkspaceProvider>
    </ThemeProvider>
  );
}
