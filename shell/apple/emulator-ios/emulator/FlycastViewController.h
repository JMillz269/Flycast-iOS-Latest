/*
	Copyright 2021 flyinghead

	This file is part of Flycast.

	Flycast is free software: you can redistribute it and/or modify
	it under the terms of the GNU General Public License as published by
	the Free Software Foundation, either version 2 of the License, or
	(at your option) any later version.

	Flycast is distributed in the hope that it will be useful,
	but WITHOUT ANY WARRANTY; without even the implied warranty of
	MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
	GNU General Public License for more details.

	You should have received a copy of the GNU General Public License
	along with Flycast.  If not, see <https://www.gnu.org/licenses/>.
*/
#import <UIKit/UIKit.h>
#import <GLKit/GLKit.h>
#import "iCade-iOS/iCadeReaderView.h"

@interface FlycastViewController : GLKViewController <iCadeEventDelegate>

@end

// Copies (move == NO) or moves game files into Documents/ROMS on a background
// queue, rescans the game list, then calls completion on the main queue.
void iosImportGames(NSArray<NSURL *> *urls, BOOL move, void (^completion)(NSArray<NSURL *> *imported, NSError *lastError));
// True if url is inside the app's Documents folder.
BOOL iosIsInsideDocuments(NSURL *url);
