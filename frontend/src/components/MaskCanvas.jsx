import React, {
  forwardRef,
  useCallback,
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
} from 'react';
import {
  Box,
  Button,
  Card,
  CardContent,
  Chip,
  Divider,
  FormControlLabel,
  IconButton,
  Slider,
  Stack,
  Switch,
  ToggleButton,
  ToggleButtonGroup,
  Tooltip,
  Typography,
} from '@mui/material';
import BrushIcon from '@mui/icons-material/Brush';
import AutoFixOffIcon from '@mui/icons-material/AutoFixOff';
import CropSquareIcon from '@mui/icons-material/CropSquare';
import RadioButtonUncheckedIcon from '@mui/icons-material/RadioButtonUnchecked';
import PanToolAltIcon from '@mui/icons-material/PanToolAlt';
import UndoIcon from '@mui/icons-material/Undo';
import RedoIcon from '@mui/icons-material/Redo';
import DeleteOutlineIcon from '@mui/icons-material/DeleteOutline';
import LayersClearIcon from '@mui/icons-material/LayersClear';
import { Canvas, Circle, FabricImage, PencilBrush, Rect } from 'fabric';
import {
  binaryMaskToRedOverlayDataUrl,
  fabricCanvasToBinaryMaskDataUrl,
} from '../utils/maskHelpers';

const MAX_STAGE_WIDTH = 760;
const MAX_STAGE_HEIGHT = 520;

function computeDisplaySize(nativeW, nativeH) {
  if (!nativeW || !nativeH) return { width: 640, height: 420 };
  const scale = Math.min(MAX_STAGE_WIDTH / nativeW, MAX_STAGE_HEIGHT / nativeH, 1.5);
  return {
    width: Math.max(200, Math.round(nativeW * scale)),
    height: Math.max(160, Math.round(nativeH * scale)),
  };
}

const MaskCanvas = forwardRef(function MaskCanvas(
  { activeImage, autoMaskBase64, onMaskChange },
  ref
) {
  const canvasElRef = useRef(null);
  const fabricRef = useRef(null);
  const toolRef = useRef('brush');
  const brushSizeRef = useRef(22);
  const historyRef = useRef([]);
  const historyIdxRef = useRef(-1);
  const isRestoringRef = useRef(false);
  const shapeDraftRef = useRef(null);

  const [tool, setTool] = useState('brush');
  const [brushSize, setBrushSize] = useState(22);
  const [maskOpacity, setMaskOpacity] = useState(0.58);
  const [showMask, setShowMask] = useState(true);
  const [canUndo, setCanUndo] = useState(false);
  const [canRedo, setCanRedo] = useState(false);
  const [hasSelection, setHasSelection] = useState(false);
  const [displaySize, setDisplaySize] = useState({ width: 640, height: 420 });

  useEffect(() => {
    toolRef.current = tool;
  }, [tool]);

  useEffect(() => {
    brushSizeRef.current = brushSize;
  }, [brushSize]);

  const syncHistoryFlags = useCallback(() => {
    setCanUndo(historyIdxRef.current > 0);
    setCanRedo(historyIdxRef.current < historyRef.current.length - 1);
  }, []);

  const emitBinaryMask = useCallback(async () => {
    if (!fabricRef.current || !activeImage || !onMaskChange) return;
    const exported = await fabricCanvasToBinaryMaskDataUrl(
      fabricRef.current,
      activeImage.width,
      activeImage.height
    );
    if (exported) {
      onMaskChange(exported);
    }
  }, [activeImage, onMaskChange]);

  const pushSnapshot = useCallback(
    (emit = true) => {
      const canvas = fabricRef.current;
      if (!canvas || isRestoringRef.current) return;
      const json = canvas.toObject(['data', 'globalCompositeOperation']);
      const sliced = historyRef.current.slice(0, historyIdxRef.current + 1);
      sliced.push(json);
      historyRef.current = sliced;
      historyIdxRef.current = sliced.length - 1;
      syncHistoryFlags();
      if (emit) emitBinaryMask();
    },
    [emitBinaryMask, syncHistoryFlags]
  );

  // Initialize Fabric.js canvas whenever activeImage changes
  useEffect(() => {
    if (!activeImage || !canvasElRef.current) return undefined;

    const size = computeDisplaySize(activeImage.width, activeImage.height);
    setDisplaySize(size);

    const canvas = new Canvas(canvasElRef.current, {
      width: size.width,
      height: size.height,
      isDrawingMode: true,
      selection: false,
      preserveObjectStacking: true,
    });

    const brush = new PencilBrush(canvas);
    brush.color = 'rgba(239, 68, 68, 0.85)';
    brush.width = brushSizeRef.current;
    brush.strokeLineCap = 'round';
    brush.strokeLineJoin = 'round';
    canvas.freeDrawingBrush = brush;

    fabricRef.current = canvas;
    historyRef.current = [canvas.toObject(['data', 'globalCompositeOperation'])];
    historyIdxRef.current = 0;
    syncHistoryFlags();

    const handlePathCreated = (opt) => {
      if (!opt?.path) return;
      if (toolRef.current === 'erase') {
        opt.path.set({
          stroke: 'rgba(0,0,0,1)',
          globalCompositeOperation: 'destination-out',
          selectable: false,
          evented: false,
          data: { kind: 'eraser' },
        });
      } else {
        opt.path.set({
          data: { kind: 'manualStroke' },
        });
      }
      canvas.requestRenderAll();
      pushSnapshot(true);
    };

    const handleObjectModified = () => {
      pushSnapshot(true);
    };

    const handleSelection = () => {
      setHasSelection(Boolean(canvas.getActiveObject()));
    };

    const handleMouseDown = (opt) => {
      const currentTool = toolRef.current;
      if (currentTool !== 'rect' && currentTool !== 'circle') return;
      if (opt.target) return;

      const pointer = canvas.getViewportPoint(opt.e);
      const startX = pointer.x;
      const startY = pointer.y;

      let shape;
      if (currentTool === 'rect') {
        shape = new Rect({
          left: startX,
          top: startY,
          width: 2,
          height: 2,
          fill: 'rgba(239, 68, 68, 0.85)',
          stroke: '#b71c1c',
          strokeWidth: 1,
          data: { kind: 'manualRect' },
        });
      } else {
        shape = new Circle({
          left: startX,
          top: startY,
          radius: 1,
          fill: 'rgba(239, 68, 68, 0.85)',
          stroke: '#b71c1c',
          strokeWidth: 1,
          data: { kind: 'manualCircle' },
        });
      }

      shapeDraftRef.current = { shape, startX, startY, mode: currentTool };
      canvas.add(shape);
      canvas.requestRenderAll();
    };

    const handleMouseMove = (opt) => {
      const draft = shapeDraftRef.current;
      if (!draft) return;
      const pointer = canvas.getViewportPoint(opt.e);
      const { shape, startX, startY, mode } = draft;
      if (mode === 'rect') {
        const left = Math.min(startX, pointer.x);
        const top = Math.min(startY, pointer.y);
        shape.set({
          left,
          top,
          width: Math.max(4, Math.abs(pointer.x - startX)),
          height: Math.max(4, Math.abs(pointer.y - startY)),
        });
      } else {
        const radius = Math.max(3, Math.hypot(pointer.x - startX, pointer.y - startY) / 2);
        const left = Math.min(startX, pointer.x);
        const top = Math.min(startY, pointer.y);
        shape.set({ left, top, radius });
      }
      shape.setCoords();
      canvas.requestRenderAll();
    };

    const handleMouseUp = () => {
      if (!shapeDraftRef.current) return;
      shapeDraftRef.current = null;
      pushSnapshot(true);
    };

    canvas.on('path:created', handlePathCreated);
    canvas.on('object:modified', handleObjectModified);
    canvas.on('selection:created', handleSelection);
    canvas.on('selection:updated', handleSelection);
    canvas.on('selection:cleared', handleSelection);
    canvas.on('mouse:down', handleMouseDown);
    canvas.on('mouse:move', handleMouseMove);
    canvas.on('mouse:up', handleMouseUp);

    return () => {
      canvas.off('path:created', handlePathCreated);
      canvas.off('object:modified', handleObjectModified);
      canvas.off('selection:created', handleSelection);
      canvas.off('selection:updated', handleSelection);
      canvas.off('selection:cleared', handleSelection);
      canvas.off('mouse:down', handleMouseDown);
      canvas.off('mouse:move', handleMouseMove);
      canvas.off('mouse:up', handleMouseUp);
      canvas.dispose();
      fabricRef.current = null;
    };
  }, [activeImage?.image_id]);

  // Apply tool & brush settings dynamically
  useEffect(() => {
    const canvas = fabricRef.current;
    if (!canvas) return;

    const isDraw = tool === 'brush' || tool === 'erase';
    canvas.isDrawingMode = isDraw;
    canvas.selection = tool === 'select';

    if (canvas.freeDrawingBrush) {
      canvas.freeDrawingBrush.width = brushSize;
      canvas.freeDrawingBrush.color =
        tool === 'erase' ? 'rgba(0, 0, 0, 1)' : 'rgba(239, 68, 68, 0.85)';
    }

    canvas.getObjects().forEach((obj) => {
      const kind = obj.data?.kind;
      const editable = kind !== 'autoMask' && kind !== 'eraser';
      obj.set({
        selectable: tool === 'select' && editable,
        evented: tool === 'select' && editable,
      });
    });

    if (tool !== 'select') {
      canvas.discardActiveObject();
      setHasSelection(false);
    }
    canvas.requestRenderAll();
  }, [tool, brushSize]);

  // Load auto-detected mask onto Fabric canvas when autoMaskBase64 changes
  useEffect(() => {
    const canvas = fabricRef.current;
    if (!canvas || !autoMaskBase64) return;

    let cancelled = false;
    (async () => {
      const overlayUrl = await binaryMaskToRedOverlayDataUrl(autoMaskBase64);
      if (cancelled || !fabricRef.current) return;
      const img = await FabricImage.fromURL(overlayUrl);
      if (cancelled || !fabricRef.current) return;

      // Replace previous autoMask and eraser layers on fresh detection
      const toRemove = canvas
        .getObjects()
        .filter((o) => o.data?.kind === 'autoMask' || o.data?.kind === 'eraser');
      toRemove.forEach((o) => canvas.remove(o));

      img.set({
        left: 0,
        top: 0,
        scaleX: canvas.getWidth() / (img.width || canvas.getWidth()),
        scaleY: canvas.getHeight() / (img.height || canvas.getHeight()),
        selectable: false,
        evented: false,
        data: { kind: 'autoMask' },
      });

      canvas.insertAt(0, img);
      canvas.requestRenderAll();
      pushSnapshot(false);
    })();

    return () => {
      cancelled = true;
    };
  }, [autoMaskBase64, pushSnapshot]);

  const handleUndo = useCallback(async () => {
    const canvas = fabricRef.current;
    if (!canvas || historyIdxRef.current <= 0) return;
    isRestoringRef.current = true;
    historyIdxRef.current -= 1;
    await canvas.loadFromJSON(historyRef.current[historyIdxRef.current]);
    canvas.requestRenderAll();
    isRestoringRef.current = false;
    syncHistoryFlags();
    emitBinaryMask();
  }, [emitBinaryMask, syncHistoryFlags]);

  const handleRedo = useCallback(async () => {
    const canvas = fabricRef.current;
    if (!canvas || historyIdxRef.current >= historyRef.current.length - 1) return;
    isRestoringRef.current = true;
    historyIdxRef.current += 1;
    await canvas.loadFromJSON(historyRef.current[historyIdxRef.current]);
    canvas.requestRenderAll();
    isRestoringRef.current = false;
    syncHistoryFlags();
    emitBinaryMask();
  }, [emitBinaryMask, syncHistoryFlags]);

  const handleDeleteSelected = useCallback(() => {
    const canvas = fabricRef.current;
    if (!canvas) return;
    const active = canvas.getActiveObjects();
    if (!active.length) return;
    active.forEach((obj) => canvas.remove(obj));
    canvas.discardActiveObject();
    setHasSelection(false);
    canvas.requestRenderAll();
    pushSnapshot(true);
  }, [pushSnapshot]);

  const handleClearMask = useCallback(() => {
    const canvas = fabricRef.current;
    if (!canvas) return;
    canvas.clear();
    canvas.requestRenderAll();
    pushSnapshot(true);
  }, [pushSnapshot]);

  useImperativeHandle(
    ref,
    () => ({
      async exportBinaryMask() {
        if (!fabricRef.current || !activeImage) return null;
        return fabricCanvasToBinaryMaskDataUrl(
          fabricRef.current,
          activeImage.width,
          activeImage.height
        );
      },
      clearMask() {
        handleClearMask();
      },
    }),
    [activeImage, handleClearMask]
  );

  return (
    <Card variant="outlined">
      <CardContent>
        <Stack
          direction={{ xs: 'column', sm: 'row' }}
          justifyContent="space-between"
          alignItems={{ xs: 'flex-start', sm: 'center' }}
          spacing={1}
          mb={1.5}
        >
          <Box>
            <Typography variant="subtitle1">
              2. Interactive Fabric.js Mask Editor
            </Typography>
            <Typography variant="caption" color="text.secondary">
              Draw, erase, or place &amp; resize missing-region shapes over the damaged image
            </Typography>
          </Box>
          <Chip
            size="small"
            label={
              activeImage
                ? `${activeImage.width} × ${activeImage.height} px`
                : 'No image loaded'
            }
            variant="outlined"
          />
        </Stack>

        {/* Drawing & Editing Toolbar */}
        <Stack
          direction="row"
          flexWrap="wrap"
          alignItems="center"
          gap={1.25}
          sx={{
            p: 1.25,
            mb: 1.5,
            bgcolor: '#f7faf8',
            borderRadius: 2,
            border: '1px solid #e0e8e3',
          }}
        >
          <ToggleButtonGroup
            size="small"
            value={tool}
            exclusive
            disabled={!activeImage}
            onChange={(_e, next) => {
              if (next) setTool(next);
            }}
          >
            <ToggleButton value="brush">
              <Tooltip title="Draw Mask Brush">
                <Stack direction="row" spacing={0.5} alignItems="center">
                  <BrushIcon fontSize="small" />
                  <span>Draw</span>
                </Stack>
              </Tooltip>
            </ToggleButton>
            <ToggleButton value="erase">
              <Tooltip title="Erase Mask Regions">
                <Stack direction="row" spacing={0.5} alignItems="center">
                  <AutoFixOffIcon fontSize="small" />
                  <span>Erase</span>
                </Stack>
              </Tooltip>
            </ToggleButton>
            <ToggleButton value="rect">
              <Tooltip title="Draw Missing Section Rectangle">
                <Stack direction="row" spacing={0.5} alignItems="center">
                  <CropSquareIcon fontSize="small" />
                  <span>Box</span>
                </Stack>
              </Tooltip>
            </ToggleButton>
            <ToggleButton value="circle">
              <Tooltip title="Draw Hole Circle">
                <Stack direction="row" spacing={0.5} alignItems="center">
                  <RadioButtonUncheckedIcon fontSize="small" />
                  <span>Hole</span>
                </Stack>
              </Tooltip>
            </ToggleButton>
            <ToggleButton value="select">
              <Tooltip title="Select & Modify Manual Regions">
                <Stack direction="row" spacing={0.5} alignItems="center">
                  <PanToolAltIcon fontSize="small" />
                  <span>Modify</span>
                </Stack>
              </Tooltip>
            </ToggleButton>
          </ToggleButtonGroup>

          <Divider orientation="vertical" flexItem />

          <Stack direction="row" spacing={1} alignItems="center" sx={{ minWidth: 150 }}>
            <Typography variant="caption" color="text.secondary">
              Brush: {brushSize}px
            </Typography>
            <Slider
              size="small"
              min={4}
              max={80}
              value={brushSize}
              disabled={!activeImage}
              onChange={(_e, val) => setBrushSize(val)}
              sx={{ width: 90 }}
            />
          </Stack>

          <Stack direction="row" spacing={1} alignItems="center" sx={{ minWidth: 150 }}>
            <Typography variant="caption" color="text.secondary">
              Opacity
            </Typography>
            <Slider
              size="small"
              min={0.15}
              max={0.95}
              step={0.05}
              value={maskOpacity}
              disabled={!activeImage}
              onChange={(_e, val) => setMaskOpacity(val)}
              sx={{ width: 80 }}
            />
          </Stack>

          <FormControlLabel
            control={
              <Switch
                size="small"
                checked={showMask}
                onChange={(e) => setShowMask(e.target.checked)}
                disabled={!activeImage}
              />
            }
            label={<Typography variant="caption">Show mask</Typography>}
            sx={{ mr: 0 }}
          />

          <Box sx={{ flexGrow: 1 }} />

          <Stack direction="row" spacing={0.5}>
            <Tooltip title="Undo">
              <span>
                <IconButton size="small" disabled={!canUndo} onClick={handleUndo}>
                  <UndoIcon fontSize="small" />
                </IconButton>
              </span>
            </Tooltip>
            <Tooltip title="Redo">
              <span>
                <IconButton size="small" disabled={!canRedo} onClick={handleRedo}>
                  <RedoIcon fontSize="small" />
                </IconButton>
              </span>
            </Tooltip>
            {hasSelection && (
              <Button
                size="small"
                color="error"
                variant="outlined"
                startIcon={<DeleteOutlineIcon />}
                onClick={handleDeleteSelected}
              >
                Delete
              </Button>
            )}
            <Tooltip title="Clear Entire Mask">
              <span>
                <IconButton
                  size="small"
                  color="error"
                  disabled={!activeImage}
                  onClick={handleClearMask}
                >
                  <LayersClearIcon fontSize="small" />
                </IconButton>
              </span>
            </Tooltip>
          </Stack>
        </Stack>

        {/* Canvas Stage */}
        <Box
          className="checkerboard-bg"
          sx={{
            minHeight: 420,
            borderRadius: 2,
            border: '1px solid #d7e0da',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            p: 2,
            overflow: 'auto',
          }}
        >
          {!activeImage ? (
            <Box textAlign="center" color="text.secondary" py={8}>
              <Typography variant="subtitle1" color="text.primary" gutterBottom>
                Upload a damaged image or select a sample image to begin
              </Typography>
              <Typography variant="body2">
                Once loaded, run Auto-Detect Damage and refine the mask with Fabric.js tools.
              </Typography>
            </Box>
          ) : (
            <Box
              sx={{
                position: 'relative',
                width: displaySize.width,
                height: displaySize.height,
                boxShadow: '0 4px 18px rgba(0,0,0,0.12)',
                borderRadius: 1,
                overflow: 'hidden',
                flexShrink: 0,
              }}
            >
              <img
                src={activeImage.preview_url}
                alt="Damaged original"
                style={{
                  position: 'absolute',
                  inset: 0,
                  width: displaySize.width,
                  height: displaySize.height,
                  objectFit: 'fill',
                  userSelect: 'none',
                  pointerEvents: 'none',
                }}
              />
              <Box
                sx={{
                  position: 'absolute',
                  inset: 0,
                  opacity: showMask ? maskOpacity : 0,
                  pointerEvents: showMask ? 'auto' : 'none',
                }}
              >
                <canvas ref={canvasElRef} />
              </Box>
            </Box>
          )}
        </Box>
      </CardContent>
    </Card>
  );
});

export default MaskCanvas;
