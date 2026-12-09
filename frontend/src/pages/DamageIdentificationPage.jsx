import React, { useCallback, useRef, useState } from 'react';
import {
  Alert,
  AppBar,
  Box,
  Button,
  Card,
  CardContent,
  Chip,
  Container,
  Divider,
  Grid,
  Slider,
  Stack,
  Tab,
  Tabs,
  TextField,
  Toolbar,
  Typography,
} from '@mui/material';
import AutoFixHighIcon from '@mui/icons-material/AutoFixHigh';
import SaveIcon from '@mui/icons-material/Save';
import DownloadIcon from '@mui/icons-material/Download';
import LayersIcon from '@mui/icons-material/Layers';
import ImageUploader from '../components/ImageUploader';
import MaskCanvas from '../components/MaskCanvas';
import SeverityPanel from '../components/SeverityPanel';
import DamageBreakdown from '../components/DamageBreakdown';
import PipelineInfoCard from '../components/PipelineInfoCard';
import EdgeDetectionPanel from '../components/EdgeDetectionPanel';
import { useDamagePipeline } from '../hooks/useDamagePipeline';

const ALL_TYPES = ['scratch', 'tear', 'hole', 'missing_section', 'corruption_artifact'];

export default function DamageIdentificationPage() {
  const maskCanvasRef = useRef(null);
  const {
    activeImage,
    detectionResult,
    severityReport,
    savedMasks,
    samples,
    pipelineStatus,
    loading,
    statusMessage,
    errorMessage,
    setErrorMessage,
    uploadImage,
    loadSample,
    runDetection,
    reclassifySeverity,
    saveFinalMask,
  } = useDamagePipeline();

  const [sensitivity, setSensitivity] = useState(0.55);
  const [dilationPx, setDilationPx] = useState(2);
  const [selectedTypes, setSelectedTypes] = useState(ALL_TYPES);
  const [maskNotes, setMaskNotes] = useState('');
  const [latestMaskDataUrl, setLatestMaskDataUrl] = useState(null);
  const [activePhaseTab, setActivePhaseTab] = useState(0);

  const handleToggleType = useCallback((typeKey) => {
    setSelectedTypes((prev) =>
      prev.includes(typeKey) ? prev.filter((item) => item !== typeKey) : [...prev, typeKey]
    );
  }, []);

  const handleDetect = async () => {
    const res = await runDetection({
      sensitivity,
      mode: 'auto',
      includeTypes: selectedTypes,
      dilationPx,
    });
    if (res) {
      setLatestMaskDataUrl(res.mask_base64);
    }
  };

  const handleCanvasMaskChange = useCallback(
    async ({ dataUrl }) => {
      setLatestMaskDataUrl(dataUrl);
      await reclassifySeverity(dataUrl);
    },
    [reclassifySeverity]
  );

  const handleSaveMask = async () => {
    if (!maskCanvasRef.current) return;
    const exported = await maskCanvasRef.current.exportBinaryMask();
    const maskToSave = exported?.dataUrl || latestMaskDataUrl;
    if (!maskToSave) {
      setErrorMessage('Draw or detect a damage mask before saving.');
      return;
    }
    const sourceMode = detectionResult ? 'hybrid' : 'manual';
    await saveFinalMask({
      maskBase64: maskToSave,
      sourceMode,
      notes: maskNotes,
    });
  };

  return (
    <Box sx={{ minHeight: '100vh', pb: 6 }}>
      <AppBar position="static" color="primary" elevation={0}>
        <Toolbar>
          <LayersIcon sx={{ mr: 1.5 }} />
          <Box sx={{ flexGrow: 1 }}>
            <Typography variant="h6" lineHeight={1.2}>
              AI Missing Piece Reconstruction
            </Typography>
            <Typography variant="caption" sx={{ opacity: 0.85 }}>
              Phase 3 Damage Identification &amp; Phase 4 Structural Edge Detection
            </Typography>
          </Box>
          <Chip
            label={activePhaseTab === 0 ? 'Phase 3 — Damage Identification' : 'Phase 4 — Edge Detection'}
            size="small"
            sx={{ bgcolor: 'rgba(255,255,255,0.16)', color: '#fff', fontWeight: 600 }}
          />
        </Toolbar>
      </AppBar>

      <Box sx={{ bgcolor: 'background.paper', borderBottom: '1px solid #e0e8e3' }}>
        <Container maxWidth="xl">
          <Tabs
            value={activePhaseTab}
            onChange={(_e, val) => setActivePhaseTab(val)}
            textColor="primary"
            indicatorColor="primary"
          >
            <Tab label="Phase 3: Damage Region Identification" />
            <Tab label="Phase 4: Structural Analysis — Edge Detection" />
          </Tabs>
        </Container>
      </Box>

      <Container maxWidth="xl" sx={{ mt: 3 }}>
        {activePhaseTab === 1 ? (
          <EdgeDetectionPanel />
        ) : (
          <>
        {errorMessage && (
          <Alert severity="error" onClose={() => setErrorMessage(null)} sx={{ mb: 2 }}>
            {errorMessage}
          </Alert>
        )}
        {statusMessage && (
          <Alert severity="success" sx={{ mb: 2 }}>
            {statusMessage}
          </Alert>
        )}

        <Grid container spacing={2.5} alignItems="flex-start">
          {/* Left Column: Upload, Detection Controls, Category Breakdown */}
          <Grid item xs={12} md={4} lg={3}>
            <Stack spacing={2}>
              <ImageUploader
                activeImage={activeImage}
                samples={samples}
                loading={loading.upload}
                onUpload={uploadImage}
                onLoadSample={loadSample}
              />

              <Card variant="outlined">
                <CardContent>
                  <Typography variant="subtitle1" gutterBottom>
                    Auto-Detect Controls
                  </Typography>

                  <Typography variant="caption" color="text.secondary">
                    Detection Sensitivity: {Math.round(sensitivity * 100)}%
                  </Typography>
                  <Slider
                    size="small"
                    min={0.15}
                    max={0.95}
                    step={0.05}
                    value={sensitivity}
                    disabled={!activeImage || loading.detect}
                    onChange={(_e, v) => setSensitivity(v)}
                  />

                  <Typography variant="caption" color="text.secondary">
                    Mask Margin Dilation: {dilationPx} px
                  </Typography>
                  <Slider
                    size="small"
                    min={0}
                    max={8}
                    step={1}
                    value={dilationPx}
                    disabled={!activeImage || loading.detect}
                    onChange={(_e, v) => setDilationPx(v)}
                  />

                  <Button
                    fullWidth
                    variant="contained"
                    startIcon={<AutoFixHighIcon />}
                    disabled={!activeImage || loading.detect || selectedTypes.length === 0}
                    onClick={handleDetect}
                    sx={{ mt: 1 }}
                  >
                    {loading.detect ? 'Detecting Damage...' : 'Auto-Detect Damage'}
                  </Button>
                </CardContent>
              </Card>

              <DamageBreakdown
                detectionResult={detectionResult}
                selectedTypes={selectedTypes}
                onToggleType={handleToggleType}
              />
            </Stack>
          </Grid>

          {/* Center Column: Interactive Fabric.js Mask Editor */}
          <Grid item xs={12} md={8} lg={6}>
            <MaskCanvas
              ref={maskCanvasRef}
              activeImage={activeImage}
              autoMaskBase64={detectionResult?.mask_base64 || null}
              onMaskChange={handleCanvasMaskChange}
            />
          </Grid>

          {/* Right Column: Severity Display, Save Mask, Saved Masks History, CV/AI Distinction */}
          <Grid item xs={12} lg={3}>
            <Stack spacing={2}>
              <SeverityPanel severity={severityReport} loading={loading.severity} />

              <Card variant="outlined">
                <CardContent>
                  <Typography variant="subtitle1" gutterBottom>
                    4. Save Final Damage Mask
                  </Typography>
                  <TextField
                    fullWidth
                    size="small"
                    multiline
                    rows={2}
                    label="Mask notes (optional)"
                    placeholder="e.g. Added manual strokes over upper-right tear"
                    value={maskNotes}
                    onChange={(e) => setMaskNotes(e.target.value)}
                    disabled={!activeImage}
                    sx={{ mb: 1.5 }}
                  />
                  <Button
                    fullWidth
                    variant="contained"
                    color="primary"
                    startIcon={<SaveIcon />}
                    disabled={!activeImage || loading.save}
                    onClick={handleSaveMask}
                  >
                    {loading.save ? 'Saving Mask...' : 'Save Generated Mask'}
                  </Button>

                  {savedMasks.length > 0 && (
                    <>
                      <Divider sx={{ my: 2 }} />
                      <Typography variant="caption" fontWeight={700} color="text.secondary">
                        SAVED MASKS ({savedMasks.length})
                      </Typography>
                      <Stack spacing={1} mt={1}>
                        {savedMasks.map((m) => (
                          <Box
                            key={m.id}
                            sx={{
                              p: 1,
                              borderRadius: 1.5,
                              border: '1px solid #e0e8e3',
                              bgcolor: '#fafcf9',
                            }}
                          >
                            <Stack direction="row" justifyContent="space-between" alignItems="center">
                              <Typography variant="caption" fontWeight={700}>
                                {m.severity_label} ({m.coverage_percent.toFixed(2)}%)
                              </Typography>
                              <Chip label={m.source_mode} size="small" />
                            </Stack>
                            <Stack direction="row" spacing={1} mt={1}>
                              <Button
                                size="small"
                                variant="outlined"
                                startIcon={<DownloadIcon />}
                                href={m.mask_url}
                                target="_blank"
                                rel="noreferrer"
                              >
                                Binary PNG
                              </Button>
                              <Button
                                size="small"
                                variant="text"
                                href={m.overlay_url}
                                target="_blank"
                                rel="noreferrer"
                              >
                                Overlay
                              </Button>
                            </Stack>
                          </Box>
                        ))}
                      </Stack>
                    </>
                  )}
                </CardContent>
              </Card>

              <PipelineInfoCard pipelineStatus={pipelineStatus} />
            </Stack>
          </Grid>
        </Grid>
          </>
        )}
      </Container>
    </Box>
  );
}
