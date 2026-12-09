import React, { useRef, useState } from 'react';
import {
  Alert,
  Box,
  Button,
  Card,
  CardContent,
  Chip,
  Divider,
  FormControl,
  Grid,
  InputLabel,
  LinearProgress,
  MenuItem,
  Select,
  Slider,
  Stack,
  Typography,
} from '@mui/material';
import TimelineIcon from '@mui/icons-material/Timeline';
import CloudUploadIcon from '@mui/icons-material/CloudUpload';
import DownloadIcon from '@mui/icons-material/Download';
import { useEdgeDetection } from '../hooks/useEdgeDetection';

export default function EdgeDetectionPanel() {
  const fileInputRef = useRef(null);
  const {
    activeImage,
    setActiveImage,
    uploadedImages,
    edgeResult,
    edgeHistory,
    loading,
    uploading,
    error,
    setError,
    uploadForEdgeDetection,
    runEdgeDetection,
  } = useEdgeDetection();

  const [minThreshold, setMinThreshold] = useState(50);
  const [maxThreshold, setMaxThreshold] = useState(150);
  const [blurKernelSize, setBlurKernelSize] = useState(5);

  const handleUpload = (e) => {
    const file = e.target.files?.[0];
    if (file) uploadForEdgeDetection(file);
    e.target.value = '';
  };

  return (
    <Box>
      {error && (
        <Alert severity="error" onClose={() => setError(null)} sx={{ mb: 2 }}>
          {error}
        </Alert>
      )}

      <Grid container spacing={2.5} alignItems="flex-start">
        {/* Controls Column */}
        <Grid item xs={12} md={4} lg={3}>
          <Stack spacing={2}>
            <Card variant="outlined">
              <CardContent>
                <Typography variant="subtitle1" gutterBottom>
                  Source Image
                </Typography>

                <FormControl fullWidth size="small" sx={{ mb: 1.5 }}>
                  <InputLabel id="edge-image-select-label">Uploaded Images</InputLabel>
                  <Select
                    labelId="edge-image-select-label"
                    label="Uploaded Images"
                    value={activeImage?.image_id || ''}
                    onChange={(e) => {
                      const found = uploadedImages.find((img) => img.image_id === e.target.value);
                      if (found) setActiveImage(found);
                    }}
                  >
                    {uploadedImages.map((img) => (
                      <MenuItem key={img.image_id} value={img.image_id}>
                        {img.original_name} ({img.width}×{img.height})
                      </MenuItem>
                    ))}
                  </Select>
                </FormControl>

                <Button
                  fullWidth
                  variant="outlined"
                  startIcon={<CloudUploadIcon />}
                  disabled={uploading}
                  onClick={() => fileInputRef.current?.click()}
                >
                  {uploading ? 'Uploading...' : 'Upload Another Image'}
                </Button>
                <input
                  ref={fileInputRef}
                  type="file"
                  hidden
                  accept="image/png,image/jpeg,image/webp,image/tiff,.tif,.tiff"
                  onChange={handleUpload}
                />
                {uploading && <LinearProgress sx={{ mt: 1 }} />}
              </CardContent>
            </Card>

            <Card variant="outlined">
              <CardContent>
                <Stack direction="row" justifyContent="space-between" alignItems="center" mb={1}>
                  <Typography variant="subtitle1">Canny Parameters</Typography>
                  <Chip label="OpenCV" size="small" variant="outlined" />
                </Stack>

                <Typography variant="caption" color="text.secondary">
                  Min Threshold: {minThreshold}
                </Typography>
                <Slider
                  size="small"
                  min={0}
                  max={300}
                  step={5}
                  value={minThreshold}
                  disabled={loading}
                  onChange={(_e, val) => setMinThreshold(val)}
                />

                <Typography variant="caption" color="text.secondary">
                  Max Threshold: {maxThreshold}
                </Typography>
                <Slider
                  size="small"
                  min={10}
                  max={500}
                  step={5}
                  value={maxThreshold}
                  disabled={loading}
                  onChange={(_e, val) => setMaxThreshold(val)}
                />

                <FormControl fullWidth size="small" sx={{ mt: 1.5, mb: 2 }}>
                  <InputLabel id="blur-kernel-label">Gaussian Blur Kernel</InputLabel>
                  <Select
                    labelId="blur-kernel-label"
                    label="Gaussian Blur Kernel"
                    value={blurKernelSize}
                    disabled={loading}
                    onChange={(e) => setBlurKernelSize(Number(e.target.value))}
                  >
                    <MenuItem value={3}>3 × 3 (fine detail)</MenuItem>
                    <MenuItem value={5}>5 × 5 (balanced)</MenuItem>
                    <MenuItem value={7}>7 × 7 (strong denoising)</MenuItem>
                    <MenuItem value={9}>9 × 9 (heavy smoothing)</MenuItem>
                  </Select>
                </FormControl>

                <Button
                  fullWidth
                  variant="contained"
                  color="primary"
                  startIcon={<TimelineIcon />}
                  disabled={!activeImage || loading}
                  onClick={() =>
                    runEdgeDetection({
                      minThreshold,
                      maxThreshold,
                      blurKernelSize,
                    })
                  }
                >
                  {loading ? 'Detecting Edges...' : 'Edge Detection'}
                </Button>

                {loading && <LinearProgress sx={{ mt: 1.5 }} />}
              </CardContent>
            </Card>

            {edgeHistory.length > 0 && (
              <Card variant="outlined">
                <CardContent>
                  <Typography variant="subtitle2" gutterBottom>
                    Saved Edge Outputs ({edgeHistory.length})
                  </Typography>
                  <Stack spacing={1}>
                    {edgeHistory.slice(0, 5).map((item) => (
                      <Box
                        key={item.id}
                        sx={{
                          p: 1,
                          borderRadius: 1.5,
                          border: '1px solid #e0e8e3',
                          bgcolor: '#fafcf9',
                        }}
                      >
                        <Typography variant="caption" fontWeight={700} display="block">
                          Canny ({item.min_threshold} / {item.max_threshold}) · {item.blur_kernel_size}×{item.blur_kernel_size}
                        </Typography>
                        <Typography variant="caption" color="text.secondary" display="block">
                          {item.width}×{item.height} px · {item.edge_density_percent.toFixed(2)}% edges
                        </Typography>
                        <Button
                          size="small"
                          startIcon={<DownloadIcon />}
                          href={item.edge_url}
                          target="_blank"
                          rel="noreferrer"
                          sx={{ mt: 0.5, px: 0 }}
                        >
                          Download Edge PNG
                        </Button>
                      </Box>
                    ))}
                  </Stack>
                </CardContent>
              </Card>
            )}
          </Stack>
        </Grid>

        {/* Side-by-Side Original vs Edge Map Display */}
        <Grid item xs={12} md={8} lg={9}>
          <Grid container spacing={2}>
            <Grid item xs={12} md={6}>
              <Card variant="outlined">
                <CardContent>
                  <Stack direction="row" justifyContent="space-between" alignItems="center" mb={1.5}>
                    <Typography variant="subtitle1">Original Image</Typography>
                    {activeImage && (
                      <Chip
                        size="small"
                        label={`${activeImage.width} × ${activeImage.height} px`}
                        variant="outlined"
                      />
                    )}
                  </Stack>
                  <Box
                    className="checkerboard-bg"
                    sx={{
                      minHeight: 380,
                      borderRadius: 2,
                      border: '1px solid #d7e0da',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      p: 1.5,
                    }}
                  >
                    {activeImage ? (
                      <Box
                        component="img"
                        src={activeImage.preview_url}
                        alt={activeImage.original_name}
                        sx={{
                          maxWidth: '100%',
                          maxHeight: 460,
                          objectFit: 'contain',
                          borderRadius: 1,
                        }}
                      />
                    ) : (
                      <Typography variant="body2" color="text.secondary">
                        Upload or select an image to preview.
                      </Typography>
                    )}
                  </Box>
                </CardContent>
              </Card>
            </Grid>

            <Grid item xs={12} md={6}>
              <Card variant="outlined">
                <CardContent>
                  <Stack direction="row" justifyContent="space-between" alignItems="center" mb={1.5}>
                    <Typography variant="subtitle1">Edge Detection Output</Typography>
                    {edgeResult && (
                      <Chip
                        size="small"
                        color="primary"
                        label={`${edgeResult.width} × ${edgeResult.height} px`}
                      />
                    )}
                  </Stack>
                  <Box
                    sx={{
                      minHeight: 380,
                      bgcolor: '#111614',
                      borderRadius: 2,
                      border: '1px solid #2b3832',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      p: 1.5,
                    }}
                  >
                    {edgeResult ? (
                      <Box
                        component="img"
                        src={edgeResult.edge_base64}
                        alt="Canny Edge Map"
                        sx={{
                          maxWidth: '100%',
                          maxHeight: 460,
                          objectFit: 'contain',
                          borderRadius: 1,
                        }}
                      />
                    ) : (
                      <Typography variant="body2" sx={{ color: '#a5b5ad' }} textAlign="center">
                        Click &ldquo;Edge Detection&rdquo; to convert to grayscale, apply Gaussian Blur, and extract Canny edges.
                      </Typography>
                    )}
                  </Box>

                  {edgeResult && (
                    <>
                      <Divider sx={{ my: 1.5 }} />
                      <Stack
                        direction="row"
                        flexWrap="wrap"
                        justifyContent="space-between"
                        alignItems="center"
                        gap={1}
                      >
                        <Typography variant="caption" color="text.secondary">
                          Saved: <strong>{edgeResult.edge_filename}</strong> ·{' '}
                          {edgeResult.edge_pixel_count.toLocaleString()} edge px (
                          {edgeResult.edge_density_percent.toFixed(2)}%) · {edgeResult.processing_ms} ms
                        </Typography>
                        <Button
                          size="small"
                          variant="outlined"
                          startIcon={<DownloadIcon />}
                          href={edgeResult.edge_url}
                          target="_blank"
                          rel="noreferrer"
                        >
                          Download Edge PNG
                        </Button>
                      </Stack>
                    </>
                  )}
                </CardContent>
              </Card>
            </Grid>
          </Grid>
        </Grid>
      </Grid>
    </Box>
  );
}
