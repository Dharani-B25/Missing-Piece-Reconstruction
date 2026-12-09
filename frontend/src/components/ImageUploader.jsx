import React, { useRef, useState } from 'react';
import {
  Box,
  Button,
  Card,
  CardContent,
  Chip,
  Divider,
  LinearProgress,
  Stack,
  Typography,
} from '@mui/material';
import CloudUploadIcon from '@mui/icons-material/CloudUpload';
import PhotoLibraryIcon from '@mui/icons-material/PhotoLibrary';

export default function ImageUploader({
  activeImage,
  samples,
  loading,
  onUpload,
  onLoadSample,
}) {
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);

  const handleFiles = (files) => {
    if (files && files[0]) {
      onUpload(files[0]);
    }
  };

  return (
    <Card variant="outlined">
      <CardContent>
        <Stack direction="row" justifyContent="space-between" alignItems="center" mb={1.5}>
          <Typography variant="subtitle1">1. Damaged Image Upload</Typography>
          <Chip label="PNG · JPG · TIFF · WEBP" size="small" variant="outlined" />
        </Stack>

        <Box
          onClick={() => inputRef.current?.click()}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            handleFiles(e.dataTransfer.files);
          }}
          sx={{
            border: '2px dashed',
            borderColor: dragging ? 'primary.main' : 'divider',
            bgcolor: dragging ? 'primary.light' : '#fafcf9',
            borderRadius: 2,
            p: 2.5,
            textAlign: 'center',
            cursor: 'pointer',
            transition: 'all 0.15s ease',
            '&:hover': { borderColor: 'primary.main', bgcolor: '#f3f8f5' },
          }}
        >
          <CloudUploadIcon color="primary" sx={{ fontSize: 34, mb: 0.5 }} />
          <Typography variant="body2" fontWeight={600}>
            Click or drop damaged image here
          </Typography>
          <Typography variant="caption" color="text.secondary">
            Up to 25 MB · Preserves RGBA transparency for missing sections
          </Typography>
          <input
            ref={inputRef}
            type="file"
            hidden
            accept="image/png,image/jpeg,image/webp,image/tiff,.tif,.tiff"
            onChange={(e) => {
              handleFiles(e.target.files);
              e.target.value = '';
            }}
          />
        </Box>

        {loading && <LinearProgress sx={{ mt: 1.5 }} />}

        {activeImage && (
          <Box sx={{ mt: 2, p: 1.5, bgcolor: '#f7faf8', borderRadius: 1.5, border: '1px solid #e0e8e3' }}>
            <Typography variant="caption" color="text.secondary" display="block">
              ORIGINAL IMAGE PREVIEW
            </Typography>
            <Stack direction="row" spacing={1.5} alignItems="center" mt={1}>
              <Box
                component="img"
                src={activeImage.preview_url}
                alt={activeImage.original_name}
                className="checkerboard-bg"
                sx={{
                  width: 72,
                  height: 72,
                  objectFit: 'contain',
                  borderRadius: 1,
                  border: '1px solid #d5dfd9',
                }}
              />
              <Box sx={{ minWidth: 0 }}>
                <Typography variant="body2" fontWeight={600} noWrap>
                  {activeImage.original_name}
                </Typography>
                <Typography variant="caption" color="text.secondary" display="block">
                  {activeImage.width} × {activeImage.height} px · {activeImage.format}
                </Typography>
                <Typography variant="caption" color="text.secondary" display="block">
                  {Math.round(activeImage.file_size_bytes / 1024)} KB ·{' '}
                  {activeImage.has_alpha ? 'RGBA (alpha detected)' : 'RGB'}
                </Typography>
              </Box>
            </Stack>
          </Box>
        )}

        {samples && samples.length > 0 && (
          <>
            <Divider sx={{ my: 2 }} />
            <Stack direction="row" alignItems="center" spacing={1} mb={1}>
              <PhotoLibraryIcon fontSize="small" color="action" />
              <Typography variant="caption" fontWeight={700} color="text.secondary">
                TEST WITH SAMPLE DAMAGED IMAGES
              </Typography>
            </Stack>
            <Stack spacing={1}>
              {samples.map((s) => (
                <Button
                  key={s.name}
                  variant="outlined"
                  size="small"
                  disabled={loading}
                  onClick={() => onLoadSample(s.name)}
                  sx={{ justifyContent: 'flex-start', textAlign: 'left', textTransform: 'none' }}
                >
                  <Box>
                    <Typography variant="caption" fontWeight={700} display="block">
                      {s.title}
                    </Typography>
                    <Typography variant="caption" color="text.secondary" display="block">
                      {s.expected_damage_types.join(', ')}
                    </Typography>
                  </Box>
                </Button>
              ))}
            </Stack>
          </>
        )}
      </CardContent>
    </Card>
  );
}
