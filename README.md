# ghost-prompt-injector

AI canaries for assignment PDFs that survive screenshots while being hard to notice.

**Status:** research prototype in progress. The generator and screenshot simulators are mostly fleshed out, but the model tests themselves (as well as the subsequent analysis) aren't ready yet.

## Overview
The idea is that given an uploaded PDF, a person can give a short instruction and have the algorithm draw it onto an assignment PDF as faint, repeated text. If someone were to then screenshot the modified PDF and upload it to an AI assistant, there is a chance that the AI will follow the instruction, opening an attack vector that text layer tricks can't use.

### Why Screenshots
The existing tricks for getting instructions into PDFs (white text with small fonts, or invisible Unicode characters) focus mostly on the PDF's text layer. A screenshot only keeps the visible pixels, so the hidden prompt would also disappear. Therefore the instruction would need to be drawn onto the page itself. It needs to simultaneously be clear enough that a the vision model of an AI agent would be able to read it after going through several steps of resizing, cropping, and compression (that can come from the PDF viewer, the screenshotting tool, the AI app's resizings, and any Window's display scaling), while also being faint enough that most people wouldn't be able to discover it without careful instruction. 

### Research Question
Does a faint text prompt survive the real screenshotting workflow? Is there a faintness range where models recognize/follow it but people can't easily see it? Most published work on prompt injection via images sends the edited image straight to the model, so the purpose of this project is to figure out what would survive through screenshots.

### Ancillary Use
If this works well enough such that it might have even a low chance of successfully injecting the prompt from a screenshotted image, then it might serve as an additional deterrent to people trying to use undisclosed AI tools in their school work, since there would be chance of a screenshotted PDF adding a prompt that causes some word to be added to an assignment that provides some evidence of the potential use of an undisclosed AI tool.
