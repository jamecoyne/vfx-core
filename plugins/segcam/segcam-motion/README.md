# segcam

segcam finds what **Detect** asks for (what moves, what is bright, or faces and bodies) and
draws it as labelled boxes, mattes or a collage of windows. To install it, read the
[segcam README](../README.md). How it works and how to check it are in
[DEVELOPING.md](DEVELOPING.md).

## Output modes

- **Overlay**: the layer, each moving region stroked as a box with its ID chip
  (`motion#412.1` is the biggest moving thing in frame 412). Boxes, labels and the box
  colour can be switched.
- **Motion matte**: the layer cut out by the motion mask itself, softened from the grid.
- **Box matte**: the layer cut out by the segments' boxes.
- **Swarm**: a desktop collage. Each segment in a recent frame becomes a frozen tile of the frame it
  was cut from. The tiles are drawn as macOS style windows, with a title bar, buttons, rounded corners and
  a shadow. The newest is on top. A window stays until **Swarm max tiles** newer ones push it out.
  **Trail frames** sets how far back windows can come from.

**Mirror** flips the picture and the boxes for a selfie camera.

Colour hidden under transparent pixels, such as footage under an After Effects mask, isn't searched.
Swarm's windows show those parts black.

**Detect** picks Motion, Threshold or Faces only. Threshold finds areas brighter than **Level**, or
darker with **Invert**. **Auto level** picks the level for each frame. Its segments are labelled
`blob#…`.

Faces only runs no motion or threshold detection. The segments are the ticked face parts. Motion
matte comes out empty, and Box matte cuts by the face boxes.

**Swarm backdrop** puts the windows on a transparent canvas (the default), the source frame, or
black.

**Swarm overlay** draws Overlay's boxes and labels on the newest windows. A window on top of another
covers its box and label. **Boxes**, **Labels** and
**Box color** set how they look. It uses the analysis the swarm already made, so it costs much less
than a second segcam layer.

**Face**, **Eyes**, **Mouth** and **Body** turn on detection of those. Apple's Vision does the work on
macOS. Windows and Linux use ONNX Runtime models.

Resolume, the preview and the browser never wait for faces. They draw without them until the models are up. Each
render then uses the newest faces. In After Effects and Resolve a render may be part of an export,
so it waits for the models and finds that frame's own faces.

The browser finds faces with the same models as Windows. The page downloads them in the
background once segcam has drawn its first pictures: about 7 MB, and 4 MB more when **Body** is
switched on. In a browser set to save data, it waits until segcam looks for a face in a video or the
webcam. A download that fails is tried again by itself, and at once when you switch a face part on. A
browser that can't run the models draws without faces and says why in its console.

On a slow GPU, live playback finds faces and bodies less often, to leave the GPU more time for the
picture. Exports still find every frame's faces.

## Parameters

| | Choices or range | Default |
| --- | --- | --- |
| Output | Overlay, Motion matte, Box matte, Swarm | Swarm |
| Detect | Motion, Threshold, Faces only | Faces only (Motion in the browser) |
| Mirror | on or off | off |
| Sensitivity (Motion) | 0 to 100 percent | 86.4 |
| Adaptation (Motion) | 0.1 to 50 percent | 6 |
| Background (Motion) | 1 to 120 analyses | 64 |
| Minimum size (Motion) | 0 to 25 percent | 0.25 |
| Max segments (Motion) | 1 to 256 | 16 |
| Grid width (Motion) | 32 to 1024 | 192 |
| Level (Threshold) | 0 to 255 | 170 |
| Auto level (Threshold) | on or off | off |
| Invert (Threshold) | on or off | off |
| Face, Body (Faces) | on or off each | off |
| Eyes, Mouth (Faces) | on or off each | on |
| Boxes (Overlay) | on or off | on |
| Labels (Overlay) | on or off | on |
| Box color (Overlay) | red, green, blue | 0.25, 1.0, 0.4 |
| Trail frames (Swarm) | 1 to 120 | 60 |
| Swarm max tiles (Swarm) | 1 to 1000 | 100 |
| Swarm backdrop (Swarm) | Transparent, Source, Black | Transparent |
| Live windows (Swarm) | on or off | off |
| Swarm overlay (Swarm) | on or off | off |

The group is in brackets. Some sliders show a narrower range than the limit.
